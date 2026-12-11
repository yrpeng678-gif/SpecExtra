# -*- coding: utf-8 -*-
"""MS / metal-nanocluster adapter extracted from SpecExtra-1209.
This is task adaptation, not neural-network weight fine-tuning.
Preserves original chemical prompts, output fields, evidence checks and sulfur rules.
Shared image transcription, PDF extraction, caching, scheduling and HTML layout live outside this module.
"""
from specextra_common import *
from specextra_common import resolve_batches as shared_resolve_batches
from specextra_common import (_image_quotes, _compact_with_offsets, _compact, _source_quote,
                              _repair_image_quote, _add_evidence, _text_blocks, _make_wire_input)
from Step_7_Chemical_entity_evidence_retrieval import normalized_streams as _normalized_streams
import math
import re
import unicodedata

SPECTRUM_TYPE = 'MS'
ADAPTER_VERSION = 'MS-1209-v1'
EVIDENCE_GROUP = 'aliases'
EVIDENCE_ID_PREFIX = 'alias'
# None means use the existing common vision prompt/schema, without changing its cache key.
VISION_PROMPT = None
RETRY_UNRESOLVED_LOCAL = True

# === Local formula contract and evidence validation ===
# Local formula contract. Placeholders preserve known fragments; ligand abbreviations
# are intentionally not resolved by the alias task.
EVIDENCE = obj(source=enum('image','caption','related_text'),text=S)
ALIAS = obj(placeholder=S,term=S,kind=enum('whole_compound','partial_formula'),scope=NS)
FORMULA_ROW = obj(object_id=S,formula_status=enum('DIRECT_FORMULA','RESOLVED_LOCAL','NEEDS_FULLTEXT','UNRESOLVED','NOT_APPLICABLE'),molecular_formula=NS,formula_template=NS,unresolved_aliases=arr(ALIAS),evidence=arr(EVIDENCE),resolution_method=enum('DIRECT_TRANSCRIPTION','TEXT_ASSIGNMENT','CONTEXTUAL_REASONING','DEFERRED_ALIAS','NONE'),reasoning_summary=NS)
LOCAL_SCHEMA=obj(resolutions=arr(FORMULA_ROW))


def validate_composition_expression(formula):
    """Minimal syntax sanity check, not a chemical identity or ligand parser."""
    f = compact(formula)
    require(bool(re.search(r'[A-Z]', f)), 'composition has no chemical symbol')
    require(not re.search(r'[,=:;?]', f), 'composition contains a label or assignment')
    require(not re.search(r'\{A\d+\}', f), 'unresolved placeholder in composition')
    stack = []
    pairs = {')': '(', ']': '[', '}': '{'}
    for ch in f:
        if ch in '([{':
            stack.append(ch)
        elif ch in ')]}':
            require(bool(stack) and stack.pop() == pairs[ch], 'unbalanced composition brackets')
    require(not stack, 'unbalanced composition brackets')


def validate_local(data, visual, caption, related):
    validate_schema(data, LOCAL_SCHEMA)
    targets = {k: (kind, value) for k, kind, value in objects(visual)}
    ids = [r['object_id'] for r in data['resolutions']]
    require(len(ids) == len(set(ids)) and set(ids) == set(targets),
            'local results must cover all object IDs exactly once')
    for r in data['resolutions']:
        k = r['object_id']
        kind, v = targets[k]
        s, f = r['formula_status'], r['molecular_formula']
        template, aliases = r['formula_template'], r['unresolved_aliases']
        image_labels = image_evidence_quotes(v)
        image_quotes = list(image_labels)
        # An explicitly observed coordinate/unit is an observation, not a
        # chemical composition. Do not invent combinations or descriptions.
        if v.get('observed_x_value') is not None:
            image_quotes.append(str(v['observed_x_value']))
        if isinstance(v.get('observed_x_unit'), str):
            image_quotes.append(v['observed_x_unit'])
        sources = {'image': image_quotes, 'caption': [caption],
                   'related_text': [related]}
        formula_sources = image_labels + [caption, related]
        for ev in r['evidence']:
            candidates = sources[ev['source']]
            require(any(quote_in(text, ev['text']) for text in candidates),
                    f"{k}: unsupported evidence quote; source={ev['source']}; "
                    f"quote={ev['text'][:200]!r}; "
                    f"available_image_quotes={image_quotes[:8]!r}")
        method = r['resolution_method']
        summary = r['reasoning_summary']
        if method == 'CONTEXTUAL_REASONING':
            require(bool(summary) and any(ev['source'] != 'image' for ev in r['evidence']),
                    f'{k}: contextual reasoning requires a summary and text evidence')
        if s in ('DIRECT_FORMULA', 'RESOLVED_LOCAL'):
            require(f is not None and template is None and not aliases and r['evidence'],
                    f'{k}: invalid resolved row')
            validate_composition_expression(f)
            if s == 'DIRECT_FORMULA':
                require(method == 'DIRECT_TRANSCRIPTION', f'{k}: invalid direct resolution method')
                require(any(compact(f) in compact(label) for label in image_labels),
                        f'{k}: direct formula not visible')
                require(any(ev['source'] == 'image' and compact(f) in compact(ev['text']) for ev in r['evidence']),
                        f'{k}: direct formula lacks image evidence containing the formula')
            else:
                require(method in ('TEXT_ASSIGNMENT', 'CONTEXTUAL_REASONING'), f'{k}: invalid local resolution method')
                require(any(ev['source'] != 'image' for ev in r['evidence']),
                        f'{k}: local restoration lacks text evidence')
                if method == 'TEXT_ASSIGNMENT':
                    require(any(ev['source'] != 'image' and compact(f) in compact(ev['text']) for ev in r['evidence']),
                            f'{k}: derived formula must use CONTEXTUAL_REASONING with a summary')
        elif s == 'NEEDS_FULLTEXT':
            require(method in ('DEFERRED_ALIAS', 'CONTEXTUAL_REASONING'), f'{k}: invalid deferred method')
            require(f is None and template is not None and bool(aliases) and bool(r['evidence']),
                    f'{k}: missing alias/template/evidence')
            names = [a['placeholder'] for a in aliases]
            require(names == [f'{{A{i}}}' for i in range(1, len(names)+1)],
                    f'{k}: invalid alias placeholders')
            require(set(re.findall(r'\{A\d+\}', template)) == set(names),
                    f'{k}: template/alias mismatch')
            for a in aliases:
                require(template.count(a['placeholder']) == 1, f'{k}: duplicate placeholder')
                require(any(compact(a['term']) in compact(source) for source in formula_sources),
                        f'{k}: alias not present in input')
                if a['kind'] == 'whole_compound':
                    require(template == a['placeholder'] and len(aliases) == 1,
                            f'{k}: whole alias cannot have extra fragments')
            if all(a['kind'] == 'partial_formula' for a in aliases):
                reconstructed = template
                for a in aliases:
                    reconstructed = reconstructed.replace(a['placeholder'], a['term'])
                validate_composition_expression(reconstructed)
                if method != 'CONTEXTUAL_REASONING':
                    require(any(compact(reconstructed) in compact(source) for source in formula_sources),
                            f'{k}: literal partial template alters known fragments')
                # Contextual templates may have derived stoichiometry not printed verbatim.
                # Their source quotes and derivation summary are mandatory, but semantic
                # entailment is not guaranteed by this syntax/provenance validator.
        else:
            require(method == 'NONE', f'{k}: unresolved/N/A must use NONE')
            require(f is None and template is None and not aliases,
                    f'{k}: unresolved/N/A must not contain formula or aliases')
    return data


def enrich_local(visual, patch):
    data=deepcopy(visual); nodes=dict(object_nodes(data))
    for r in patch['resolutions']:
        nodes[r['object_id']]['chemical_information']={'local_formula_resolution':{k:v for k,v in r.items() if k!='object_id'}}
    return data


# === Step 6B: MS local resolution ===
# Compact wire contract only: downstream LOCAL_SCHEMA and saved JSON are unchanged.
POS_ID = {'type': 'integer', 'minimum': 1}
WIRE_ALIAS = {'type': 'object', 'properties': {
    'term': S, 'kind': enum('whole_compound', 'partial_formula'), 'scope': NS},
    'required': ['term', 'kind'], 'additionalProperties': False}
WIRE_ROW = {'type': 'object', 'properties': {
    'id': POS_ID, 'status': enum('D', 'L', 'F', 'U', 'N'),
    'formula': NS, 'method': enum('T', 'R', 'A'),
    'aliases': arr(WIRE_ALIAS), 'refs': arr(POS_ID), 'why': NS},
    'required': ['id', 'status'], 'additionalProperties': False}
WIRE_SCHEMA = obj(resolutions=arr(WIRE_ROW))
LOCAL_WIRE_VERSION = 'compact-evidence-v1'
TEXT_BLOCK_CHARS = 650

LOCAL_FORMULA_RESOLUTION_PROMPT = r'''
You are a metal nanocluster chemistry and spectroscopy expert. Reconstruct each requested object's reported chemical composition from the frozen image observations and caption/body evidence. Do not merely match literal formulas. The input contains an evidence table (id, source, exact text), requested objects with numeric IDs and object-local image reference IDs, and topology/context. Follow the evidence IDs to read labels and text. Object paths identify panel/trace/peak/inset ownership. Context objects and previous assignments are not additional targets; previous assignments are unverified hints, not source evidence.

Actively interpret the author's notation and scope: numeric tuples, variable counts, sample codes, substitutions, ligand gain/loss, adducts, fragments, charge definitions, and explicitly linked experimental/calculated plots. For example, a caption defining (x,y) as counts of TPP and DB18C6 in [Ag29(BDT)12(TPP)n(DB18C6)m]3- permits (2,1) -> [Ag29(BDT)12(TPP)2(DB18C6)]3-. Use the actual definitions, not a fixed pattern; remove zero-count groups and preserve charge and known stoichiometry. Review every requested label, including numeric ones. Do not propagate identities to unrelated peaks or assign every isotope stick a separate species. Use only the supplied observations and source text, not peak proximity, mass, polarity, typical chemistry or guesses. A uniquely supported derived formula need not be printed verbatim.

Keep named ligands (BDT, TPP, DB18C6, PET, PPh3) and SR, RS, S intact for later ligand restoration. Do not expand ligands, assume S is thiolate, or split SR into S and R. Defer genuinely unknown independent entities (e.g. L, X, R) as aliases. Preserve known fragments and counts even if part of a derived formula remains unknown. Do not treat a tuple alone as an alias.

Return {"resolutions":[...]} with exactly one row per requested numeric id. Compact status codes:
D: directly printed object-local formula. Provide formula and refs containing that exact printed composition. No method needed.
L: local text assignment or contextual derivation. Provide formula, method T (explicit text assignment) or R (reasoned derivation), and refs. T must quote the actual formula through a selected text ref. R must select text refs establishing the relationship and give a concise why (one short auditable statement of mapping/operation and charge). Select the object's image label ref when relevant.
F: needs full-text alias retrieval. Put the template in formula, with {A1}, {A2}, ... each once in order; provide aliases in the same order, each with term, kind (whole_compound or partial_formula), and scope only if explicitly defined. Whole compound template is just {A1}. Use method A for literal templates or R for derived known fragments, refs, and concise why for R. Alias terms must occur in the input. E.g. CuL2 -> Cu{A1}2, alias term L.
U: genuinely unresolved chemical identity; omit formula, method and aliases; optionally provide refs and brief why.
N: no applicable species identity; omit formula, method, aliases, why and refs. Check caption/body before classifying numerical or symbolic labels as N.

Select only existing evidence IDs. Image refs must belong to the requested object. Select the source blocks containing both the general expression and its mapping if required, not invented quotations. Python restores exact evidence strings, object paths, empty/default fields and the full output schema. Do not repeat evidence text or use long explanations. Omit unused optional fields. Return only valid JSON.
'''.strip()
LOCAL_REVIEW_PROMPT = LOCAL_FORMULA_RESOLUTION_PROMPT + '\n\n' + r'''
SECOND PASS: examine only the requested unresolved objects. Other objects are context, not targets. Look for overlooked source definitions, general formulas, variables, aliases, relative composition changes and verified inset links. Prior assignments may be wrong and cannot serve as source evidence. Do not guess or repeat already resolved rows. Return U or N if still unsupported.
'''.strip()

# 保守识别通用代称：不拆分 Li/La/Lu/Rb，也不拆分 PET、BDT、SR 等缩写。
# 仅对已明确作为化学式出现的文字启用，不扫描普通标签或全文中的单个字母。
_GENERIC_SYMBOL = re.compile(r'(?<![A-Z])[LXR](?![A-Za-z])')
_FORMULA_CHARS = re.compile(r'[A-Za-z0-9\s()\[\]+\-−·.{}]+')


def _generic_template(formula):
    if not isinstance(formula, str) or not formula.strip():
        return None
    if not _FORMULA_CHARS.fullmatch(unicodedata.normalize('NFKC', formula)):
        return None
    if len(formula.strip()) <= 1 or '{' in formula or '}' in formula:
        return None
    matches = list(_GENERIC_SYMBOL.finditer(formula))
    if not matches:
        return None
    # 防止把无化学计量/元素上下文的普通单字母标记作为部分分子式。
    if not re.search(r'\d|[A-Z][a-z]|[()\[\]]', unicodedata.normalize('NFKC', formula)):
        return None
    parts, aliases, end = [], [], 0
    for i, m in enumerate(matches, 1):
        placeholder = '{A' + str(i) + '}'
        parts.extend([formula[end:m.start()], placeholder])
        aliases.append({'term': m.group(), 'kind': 'partial_formula',
                        'placeholder': placeholder, 'scope': None})
        end = m.end()
    parts.append(formula[end:])
    return ''.join(parts), aliases


def _repair_local(data, targets, caption, related):
    """Repair literal quotes and clearly deferred aliases without changing visual observations."""
    if not isinstance(data, dict) or not isinstance(data.get('resolutions'), list):
        return data
    lookup = {t['object_id']: t for t in targets}
    for row in data['resolutions']:
        if not isinstance(row, dict) or row.get('object_id') not in lookup:
            continue
        if not isinstance(row.get('evidence'), list):
            continue
        if not all(isinstance(e, dict) and set(e) == {'source', 'text'} and
                   isinstance(e.get('text'), str) and e.get('source') in
                   ('image', 'caption', 'related_text') for e in row['evidence']):
            continue  # 结构错误交给原校验器
        if not {'formula_status', 'molecular_formula', 'formula_template', 'unresolved_aliases'} <= row.keys():
            continue
        oid = row['object_id']
        target = lookup[oid]
        fields = target['visual_fields']
        candidates = target['evidence_quotes']
        original = row['evidence']
        clean = []
        for e in original:
            source, quote = e['source'], e['text']
            if source == 'image':
                repaired = _repair_image_quote(quote, candidates)
            else:
                repaired = _source_quote(caption if source == 'caption' else related, quote)
            if repaired:
                _add_evidence(clean, source, repaired)
            if repaired != quote:
                print('[STEP 6][EVIDENCE]', oid, source,
                      'repaired' if repaired else 'unsupported quote removed')
        row['evidence'] = clean
        status = row['formula_status']
        # 优先使用当前峰的明确原始化学式，而非模型推测或其他对象的式子。
        observed = fields.get('observed_formula') if isinstance(fields, dict) else None
        derived = (status == 'RESOLVED_LOCAL' and row.get('resolution_method') == 'CONTEXTUAL_REASONING')
        generic = None if derived else _generic_template(observed)
        supporting = None
        if generic:
            supporting = ('image', observed)
        elif status in ('DIRECT_FORMULA', 'RESOLVED_LOCAL'):
            formula = row['molecular_formula']
            generic = _generic_template(formula)
            if generic and isinstance(formula, str):
                for e in clean:
                    if _source_quote(e['text'], formula) or (derived and e['source'] != 'image'):
                        supporting = (e['source'], e['text'])
                        break
        # A correct deferred template may have lost its only evidence during
        # cleanup. Restore an actual observed formula only when reconstruction
        # exactly matches it; leave all structural/placeholder checks intact.
        if status == 'NEEDS_FULLTEXT' and not clean and isinstance(observed, str):
            template = row.get('formula_template')
            aliases = row.get('unresolved_aliases')
            if isinstance(template, str) and isinstance(aliases, list) and aliases and all(
                isinstance(a, dict) and a.get('kind') == 'partial_formula' and
                isinstance(a.get('placeholder'), str) and isinstance(a.get('term'), str)
                for a in aliases
            ):
                reconstructed = template
                for a in aliases:
                    reconstructed = reconstructed.replace(a['placeholder'], a['term'])
                if compact(reconstructed) == compact(observed):
                    _add_evidence(clean, 'image', observed)
        # 已经正确输出 NEEDS_FULLTEXT 时，不重置其 scope 或已有别名。
        if generic and supporting and status != 'NEEDS_FULLTEXT':
            template, aliases = generic
            _add_evidence(clean, *supporting)
            row.update(formula_status='NEEDS_FULLTEXT', molecular_formula=None,
                       formula_template=template, unresolved_aliases=aliases,
                       resolution_method='CONTEXTUAL_REASONING' if derived else 'DEFERRED_ALIAS')
            print('[STEP 6][DEFER]', oid, template)
            continue
        # 不接受缺少相应证据的已解析状态。不能用普通峰位冒充公式证据。
        if status in ('DIRECT_FORMULA', 'RESOLVED_LOCAL'):
            formula = row['molecular_formula']
            needed = ('image',) if status == 'DIRECT_FORMULA' else ('caption', 'related_text')
            has_required = any(e['source'] in needed for e in clean)
            if not has_required and isinstance(observed, str) and isinstance(formula, str):
                if _compact(observed) == _compact(formula) and observed in candidates and not _generic_template(observed):
                    _add_evidence(clean, 'image', observed)
                    row['formula_status'] = 'DIRECT_FORMULA'
                    row['resolution_method'] = 'DIRECT_TRANSCRIPTION'
                    has_required = True
            if not has_required:
                row.update(formula_status='UNRESOLVED', molecular_formula=None,
                           formula_template=None, unresolved_aliases=[], resolution_method='NONE',
                           reasoning_summary='No verified evidence supports the proposed assignment.')
                print('[STEP 6][DEFER]', oid, 'insufficient supported evidence')
    return data


def _empty_row(oid, status='UNRESOLVED', why=None):
    return dict(object_id=oid, formula_status=status, molecular_formula=None,
                formula_template=None, unresolved_aliases=[], evidence=[],
                resolution_method='NONE', reasoning_summary=why)


def _decode_wire(wire, requested, wire_input, targets, visual, caption, related):
    """Convert compact results independently; a semantic error never wipes good rows."""
    wire_rows = {r['id']: r for r in wire_input['objects']}
    refs = {r['id']: r for r in wire_input['evidence']}
    target_by_id = {t['object_id']: t for t in targets}
    defaults = {t['object_id']: _empty_row(t['object_id']) for t in targets}
    grouped = {}
    audit = []
    for raw in wire['resolutions']:
        if raw['id'] not in requested:
            audit.append({'id': raw['id'], 'reason': 'unexpected_id_ignored'})
            continue
        grouped.setdefault(raw['id'], []).append(raw)
    output = []
    for i in requested:
        item = wire_rows[i]; oid = item['path']
        raw_rows = grouped.get(i, [])
        try:
            require(bool(raw_rows), 'missing requested row')
            raw = raw_rows[0]
            require(all(r == raw for r in raw_rows), 'conflicting duplicate rows')
            if len(raw_rows) > 1:
                audit.append({'id': i, 'object_id': oid, 'reason': 'identical_duplicate_removed'})
            status = raw['status']
            row = _empty_row(oid, {'D':'DIRECT_FORMULA','L':'RESOLVED_LOCAL','F':'NEEDS_FULLTEXT',
                                   'U':'UNRESOLVED','N':'NOT_APPLICABLE'}[status], raw.get('why'))
            for ref in dict.fromkeys(raw.get('refs', [])):
                require(ref in refs, f'unknown evidence ID {ref}')
                ev = refs[ref]
                require(ev['source'] != 'image' or ref in item['image_refs'], 'image evidence belongs to another object')
                row['evidence'].append({'source':ev['source'], 'text':ev['text']})
            if status in ('D','L','F'):
                require(bool(raw.get('formula')), 'missing formula or template')
                require(bool(row['evidence']), 'missing evidence references')
                if status == 'D':
                    row.update(molecular_formula=raw['formula'], resolution_method='DIRECT_TRANSCRIPTION')
                elif status == 'L':
                    require(raw.get('method') in ('T','R'), 'invalid local method')
                    row.update(molecular_formula=raw['formula'], resolution_method={'T':'TEXT_ASSIGNMENT','R':'CONTEXTUAL_REASONING'}[raw['method']])
                else:
                    require(raw.get('method') in ('A','R'), 'invalid deferred method')
                    row.update(formula_template=raw['formula'], resolution_method={'A':'DEFERRED_ALIAS','R':'CONTEXTUAL_REASONING'}[raw['method']],
                               unresolved_aliases=[dict(placeholder=f'{{A{j}}}', term=a['term'], kind=a['kind'], scope=a.get('scope'))
                                                   for j,a in enumerate(raw.get('aliases',[]),1)])
                if status != 'F':
                    require(not raw.get('aliases'), 'aliases on resolved row')
            else:
                require(not raw.get('formula') and not raw.get('aliases'), 'formula on unresolved or non-species row')
            _repair_local({'resolutions':[row]}, [target_by_id[oid]], caption, related)
            if status in ('D','L','F') and row['formula_status'] == 'UNRESOLVED':
                audit.append({'id':i, 'object_id':oid, 'reason':'unsupported_assignment_downgraded', 'original':raw})
            # Reuse the existing complete-schema validator; placeholder rows only
            # exist in this validation copy, never replace other valid results.
            candidate = {'resolutions':[row if key == oid else r for key,r in defaults.items()]}
            validate_local(candidate, visual, caption, related)
        except (ValueError, KeyError, TypeError) as exc:
            audit.append({'id':i,'object_id':oid,'reason':str(exc),'original':raw_rows})
            row = _empty_row(oid, why='Response did not pass evidence or composition validation.')
        output.append(row)
    return output, audit


def _call_wire(llm, prompt, request, stage):
    """Keep original LLM signature; annotate existing usage records per phase."""
    calls = getattr(llm, 'calls', None)
    before = len(calls) if isinstance(calls, list) else 0
    try:
        return llm.call(prompt, request, WIRE_SCHEMA, lambda d: validate_schema(d, WIRE_SCHEMA))
    finally:
        if isinstance(calls, list):
            for call in calls[before:]:
                if isinstance(call, dict):
                    call['task'] = stage


def _review_input(wire_input, local, wanted):
    """Keep target/parent/link context; do not resend all first-pass outputs."""
    rows = wire_input['objects']
    wanted = set(wanted)
    target_paths = [r['path'] for r in rows if r['id'] in wanted]
    def relevant(r):
        p = r['path']
        if r['kind'] in ('panel','trace','inset','inset_trace'):
            return True  # identity and topology only, not chemical output
        return any(p == q or p.startswith(q + '/') or q.startswith(p + '/') or
                   p.rsplit('/',1)[0] == q.rsplit('/',1)[0] for q in target_paths)
    # Explicit links may reference a peak outside the same region.
    linked_paths = set()
    for r in rows:
        for link in r.get('links', []):
            if link.get('linked_main_trace_id') and link.get('linked_main_peak_id'):
                linked_paths.add('main/' + link['linked_main_trace_id'] + '/' + link['linked_main_peak_id'])
    selected = [r for r in rows if r['id'] in wanted or relevant(r) or r['path'] in linked_paths]
    image_refs = {i for r in selected for i in r['image_refs']}
    prior = {r['object_id']:r for r in local['resolutions']}
    context = []
    for r in selected:
        if r['id'] in wanted:
            continue
        compact_row = dict(r)
        old = prior[r['path']]
        if old['formula_status'] in ('DIRECT_FORMULA','RESOLVED_LOCAL'):
            compact_row['prior_formula_hint'] = old['molecular_formula']
        elif old['formula_status'] == 'NEEDS_FULLTEXT':
            compact_row['prior_template_hint'] = old['formula_template']
        context.append(compact_row)
    return {'spectrum_type':wire_input['spectrum_type'],
            'objects':[r for r in rows if r['id'] in wanted], 'context_objects':context,
            'evidence':[e for e in wire_input['evidence'] if e['source']!='image' or e['id'] in image_refs],
            'unassigned_labels':wire_input['unassigned_labels']}


def _review_local(local, targets, visual, caption, related, llm, wire_input):
    by_path = {r['path']:r for r in wire_input['objects']}
    wanted = [by_path[r['object_id']]['id'] for r in local['resolutions']
              if r['formula_status']=='UNRESOLVED' or
              (visual['spectrum_type']=='MS' and r['formula_status']=='NOT_APPLICABLE' and
               by_path[r['object_id']]['kind'] in ('peak','inset_peak'))]
    audit = {'requested_object_ids':[r['path'] for r in wire_input['objects'] if r['id'] in wanted],
             'status':'NOT_RUN','changes':[]}
    if not RETRY_UNRESOLVED_LOCAL or not wanted or not (caption.strip() or related.strip()):
        return local,audit
    request = _review_input(wire_input, local, wanted)
    audit['request_chars'] = len(json.dumps(request,ensure_ascii=False))
    try:
        wire = _call_wire(llm, LOCAL_REVIEW_PROMPT, request, 'step6B_review')
        # Validate against the evidence actually transmitted on this pass.
        review_lookup = dict(wire_input, evidence=request['evidence'])
        reviewed, errors = _decode_wire(wire, wanted, review_lookup, targets, visual, caption, related)
        original = {r['object_id']:r for r in local['resolutions']}
        upgrades = {r['object_id']:r for r in reviewed if r['formula_status'] in ('RESOLVED_LOCAL','DIRECT_FORMULA','NEEDS_FULLTEXT')}
        combined = {'resolutions':[deepcopy(upgrades.get(k,r)) for k,r in original.items()]}
        validate_local(combined,visual,caption,related)
        audit.update(status='COMPLETED', review_results=reviewed, rejected_rows=errors,
                     changes=[{'object_id':k,'before':original[k],'after':r} for k,r in upgrades.items()])
        # Missing/malformed rows can be retried on next run without discarding first pass.
        if errors:
            audit['status']='PARTIAL'
        return combined,audit
    except (RuntimeError,ValueError) as exc:
        audit.update(status='FAILED',error_type=type(exc).__name__,error=str(exc))
        print('[STEP 6][REVIEW FAILED]',type(exc).__name__,flush=True)
        return local,audit


def resolve_local(folder, visual, caption, related, llm, overwrite=False, **options):
    targets=[{'object_id':k,'object_type':kind,'visual_fields':value,'evidence_quotes':_image_quotes(value)}
             for k,kind,value in objects(visual)]
    request=_make_wire_input(visual,targets,caption,related,block_chars=TEXT_BLOCK_CHARS)
    key1=digest(VERSION,LOCAL_WIRE_VERSION,LOCAL_FORMULA_RESOLUTION_PROMPT,WIRE_SCHEMA,LOCAL_SCHEMA,llm.signature,request)
    key2=digest(key1,LOCAL_REVIEW_PROMPT,RETRY_UNRESOLVED_LOCAL)
    def lcheck(d):
        return validate_local(d,visual,caption,related)
    first_path=folder/'_cache_local_first_compact.json'
    final_path=folder/'_cache_local.json'
    # Exact inputs, prompt, schema, model and policy are included in keys.
    # Explicit overwrite remains respected; automatic resume passes False.
    local=None if overwrite else cached(final_path,key2,lcheck)
    if local is None:
        first=None if overwrite else cached(first_path,key1,lcheck)
        if first is None:
            wire=_call_wire(llm,LOCAL_FORMULA_RESOLUTION_PROMPT,request,'step6B_local')
            resolved,errors=_decode_wire(wire,[r['id'] for r in request['objects']],request,targets,visual,caption,related)
            first={'resolutions':resolved}; lcheck(first)
            save_cache(first_path,key1,first)
            write_json(folder/'_local_wire_audit.json',{'response':wire,'rejected_rows':errors,'evidence':request['evidence']})
        else:
            print('[STEP 6][REUSE LOCAL FIRST]',folder.name)
        write_json(folder/'_local_first_pass.json',first)
        local,audit=_review_local(first,targets,visual,caption,related,llm,request)
        write_json(folder/'_local_reasoning_review.json',audit)
        lcheck(local)
        if audit['status'] not in ('FAILED','PARTIAL'):
            save_cache(final_path,key2,local)
        else:
            # Preserve successful review upgrades for future attempts.
            save_cache(first_path,key1,local)
            final_path.unlink(missing_ok=True)
    else:
        print('[STEP 6][REUSE LOCAL]',folder.name)
    enriched=enrich_local(visual,local); validate_preserved(visual,enriched)
    return enriched

# === Step 7: MS retrieval rules ===
METAL_NUMBER = re.compile(r'(?:Ag|Au|Cu|Pt|Pd)\s*\d')
CHEMICAL_WORD = re.compile(
    r'\b(?:denot|abbreviat|represent|defin|refer|assign|formula|ligand|cluster|compound)\w*\b', re.I
)
DEFINITION_AFTER = re.compile(
    r'^\s*(?:=|stands\s+for\b|denotes?\b|represents?\b|refers?\s+to\b|'
    r'is\s+(?:defined\s+as|abbreviated\s+as)\b)\s*\S', re.I
)
DEFINITION_BEFORE = re.compile(r'\b(?:where|with)\s*$', re.I)
FORMULA_AFTER_PAREN = re.compile(r'^\s*\(\s*(?:[A-Z][a-z]?\s*\d*){2,}\s*\)')


def _numeric_alias_ok(text, start, end):
    # Match the current occurrence, not another identical number nearby.
    before = text[max(0, start - 70):start]
    after = text[end:end + 70]
    return bool(
        re.search(r'\b(?:compound|cluster|complex|sample|species)\s*$', before, re.I)
        or (re.search(r'\(\s*$', before) and re.match(r'\s*\)', after))
        or re.match(r'\s*=', after)
    )


def _score(text, start, end, embedded=False):
    before = text[max(0, start - 100):start]
    after = text[end:end + 100]
    near = text[max(0, start - 100):min(len(text), end + 100)]
    # An equation anchored to the actual alias, e.g. where L = C10H16O6N3S.
    direct = not embedded and bool(DEFINITION_AFTER.match(after))
    score = 100 if direct else 0
    if direct and DEFINITION_BEFORE.search(before):
        score += 10
    if not embedded and FORMULA_AFTER_PAREN.match(after):
        score += 35
    # Parentheses alone are not treated as proof of definition.
    if not embedded and re.search(r'\(\s*$', before) and re.match(r'\s*\)', after):
        score += 8
    if direct and re.search(r'(?<![A-Za-z0-9])H\s*-\s*$', before):
        score += 20
    if not embedded and re.search(r'\b[A-Za-z][A-Za-z0-9-]*[- ](?:capped|protected|stabilized)\s+(?:(?:Au|Ag|Cu|Pt|Pd)\s*\d+\s*)+\(\s*$', before, re.I):
        score += 80
    if CHEMICAL_WORD.search(near):
        score += 2
    if METAL_NUMBER.search(near):
        score += 1
    if embedded:
        score += 1
    return score


def _embedded_alias_pattern(t, body, numeric):
    # Conservative extra pattern for unparenthesized ligand aliases in
    # cluster formulas: CuL2, Au25BT18, Ag29BDT12. It is a mention,
    # not a definition. Avoid unrestricted matching inside ordinary words.
    embedded_pattern = None
    compact = ''.join(t.split())
    if not numeric and re.fullmatch(r'[A-Za-z][A-Za-z0-9]*', compact):
        embedded_pattern = re.compile(
            r'(?<![A-Za-z0-9])(?:(?:Ag|Au|Cu|Pt|Pd)\s*\d*\s*)+'
            r'(?P<alias>' + body + r')(?=\s*\d+(?![a-z]))'
        )
    return embedded_pattern


def retrieve(streams, term, kind='alias', context=400, limit=12, *, normalized=None):
    from Step_7_Chemical_entity_evidence_retrieval import retrieve_literal_context
    return retrieve_literal_context(streams, term, context=context, limit=limit,
        normalized=normalized, embedded_factory=_embedded_alias_pattern,
        numeric_ok=_numeric_alias_ok, score_fn=_score)


# A distinct retrieval route for generic sulfur-bearing ligand symbols.
# These keywords are retrieval cues, never chemical identity assignments.
THIOL_CUES = re.compile(
    r'\b(?:[\w-]*thiol(?:ate|s|ates)?|mercapto[\w-]*|[\w-]*mercaptan|thiophenol|sulfhydryl|'
    r'glutathione|captopril|cysteine|thioctic\s+acid|lipoic\s+acid|'
    r'sulfide|sulphide|sulfido|sulphido|disulfide|disulphide|sulfur|sulphur)\b', re.I)
SYNTHESIS_CUES = re.compile(
    r'\b(?:synthesi[sz]\w*|prepar\w*|react\w*|add(?:ed|ition)?|'
    r'materials|reagents|experimental|ligand\s+exchange|protect\w*|'
    r'capp\w*|stabili[sz]\w*|purchased)\b', re.I)
COORDINATION_CUES = re.compile(
    r'\b(?:thiolate\w*|sulfide|sulphide|sulfido|sulphido|deprotonat\w*|'
    r'inorganic\s+sulfur|atomic\s+sulfur|sulfur\s+atoms?)\b|'
    r'\b(?:Au|Ag|Cu|Pt|Pd)\s*-\s*S\b', re.I)


def _literal_formula_pattern(formula):
    text = ''.join(norm(formula).split())
    if not text:
        return None
    return re.compile(r'(?<![A-Za-z0-9])' + r'\s*'.join(map(re.escape, text)) +
                      r'(?![A-Za-z0-9])')


def retrieve_thiol_context(streams, abbreviation, formula, sample_labels=(), *,
                           context=650, limit=24):
    """Retrieve target mentions AND synthesis/coordination passages without SR.

    Each returned item is a contiguous excerpt of a single source stream.
    Categories receive separate budgets so repeated formula mentions cannot
    crowd out the synthesis passages. Page identifiers remain unchanged.
    """
    if limit <= 0:
        return []
    formula_pat = _literal_formula_pattern(formula)
    labels = [str(x).strip() for x in sample_labels if isinstance(x, str)]
    labels = [x for x in labels if len(x) >= 4 and norm(x) != norm(formula)
              and not re.fullmatch(r'\d+(?:\.\d+)?', x)]
    label_pats = [_literal_formula_pattern(x) for x in labels[:8]]
    definition = None
    term = r'\s*'.join(re.escape(c) for c in norm(abbreviation) if not c.isspace())
    if term:
        # Search explicit definitions even for S, never every occurrence of S.
        direct = r'=|denotes?\b|represents?\b|stands\s+for\b|is\s+(?:defined\s+as|(?:an?\s+)?abbreviation\s+for)\b'
        if abbreviation=='S':
            direct += r'|is\s+(?=(?:an?\s+)?(?:atomic|inorganic|sulfid|sulphid|sulfur|sulphur|thiol))'
        definition = re.compile(r'(?<![A-Za-z0-9])(?:H\s*-\s*)?' + term +
                                r'\s*(?:' + direct + r')')
    ranked = {'target': [], 'synthesis': [], 'coordination': []}
    for index, stream in enumerate(streams):
        text = norm(stream['text'])
        if not text.strip():
            continue
        anchors = []
        if formula_pat:
            anchors.extend(('target', m) for m in formula_pat.finditer(text))
        for pat in label_pats:
            if pat:
                anchors.extend(('target', m) for m in pat.finditer(text))
        if definition:
            anchors.extend(('target', m) for m in definition.finditer(text))
        # R = ... is a separate definition path, not a search for bare R/S.
        if abbreviation != 'S':
            anchors.extend(('target', m) for m in re.finditer(r"(?<![A-Za-z0-9])R[′’']*\s*=\s*\S", text))
        for m in THIOL_CUES.finditer(text):
            near = text[max(0, m.start()-250):m.end()+250]
            if SYNTHESIS_CUES.search(near):
                anchors.append(('synthesis', m))
            if COORDINATION_CUES.search(near):
                anchors.append(('coordination', m))
        for category, m in anchors:
            lo, hi = max(0, m.start()-context), min(len(text), m.end()+context)
            excerpt = text[lo:hi]
            score = (12 * bool(formula_pat and formula_pat.search(excerpt)) +
                     8 * bool(definition and definition.search(excerpt)) +
                     5 * bool(THIOL_CUES.search(excerpt)) +
                     4 * bool(SYNTHESIS_CUES.search(excerpt)) +
                     3 * bool(COORDINATION_CUES.search(excerpt)) +
                     4 * bool(any(p and p.search(excerpt) for p in label_pats)))
            ranked[category].append((-score, stream['page'], index, lo, hi, {
                'page': stream['page'], 'region': stream['region'], 'text': excerpt,
                'retrieval_route': category}))
    for values in ranked.values():
        values.sort(key=lambda row: row[:5])
    out, spans, seen = [], [], set()
    # Interleave categories rather than consuming all of one category first.
    while any(ranked.values()) and len(out) < limit:
        for category in ('target', 'synthesis', 'coordination'):
            queue = ranked[category]
            while queue and len(out) < limit:
                _, page, idx, lo, hi, item = queue.pop(0)
                key = (page, ''.join(item['text'].split()))
                if key in seen or any(idx == j and max(0, min(hi, b)-max(lo, a)) >=
                                       .8 * max(1, min(hi-lo, b-a)) for j, a, b in spans):
                    continue
                seen.add(key); spans.append((idx, lo, hi)); out.append(item)
                break
    return out


def evidence_requests(row, data):
    """Yield grouping key, entity attributes and occurrence (without global IDs)."""
    for oid, node in object_nodes(data):
        local = node['chemical_information']['local_formula_resolution']
        for a in local['unresolved_aliases']:
            key = (a['term'], a['kind'], a['scope'])
            yield key, {'term': a['term'], 'kind': a['kind'], 'scope': a['scope']}, {
                'spectrum_id': row['spectrum_id'], 'object_id': oid,
                'placeholder': a['placeholder'], 'formula_template': local['formula_template'],
                'local_evidence': local['evidence'],
            }


def retrieve_evidence(streams, entity, *, normalized):
    return retrieve(streams, entity['term'], kind=entity['kind'], normalized=normalized)

# === Step 8: scoped thiol / sulfur resolution (original thiol_ligand_resolver.py) ===
GENERIC = re.compile(r"(?:(?:SR|RS|RSH|HSR)[′’']*[0-9]*|SH|S)")
METAL = r'(?:Au|Ag|Cu|Pt|Pd|Ni|Co|Fe|Zn|Cd|Hg|Ru|Rh|Ir|Os|Mo|W|Mn|Cr|Ti|V|Al|Sn|Pb|Bi|Sb|In|Ga|Re)'
NUM = r'[0-9₀₁₂₃₄₅₆₇₈₉]'
# Name-keyed reference, not abbreviation-keyed. These are neutral molecules.
THIOL_REFERENCE = {
    'glutathione': 'C10H17N3O6S',
    'captopril': 'C9H15NO3S',
    'thiophenol': 'C6H6S',
    'benzenethiol': 'C6H6S',
    '2-phenylethanethiol': 'C8H10S',
    'phenylethanethiol': 'C8H10S',
    'phenethyl mercaptan': 'C8H10S',
    '2-mercaptoethanol': 'C2H6OS',
    'mercaptoethanol': 'C2H6OS',
    '2-phenylethylthiol': 'C8H10S',
    'hexanethiol': 'C6H14S',
    '1-hexanethiol': 'C6H14S',
    'dodecanethiol': 'C12H26S',
    '1-dodecanethiol': 'C12H26S',
    '3-mercaptopropionic acid': 'C3H6O2S',
    'mercaptopropionic acid': 'C3H6O2S',
    'thioglycolic acid': 'C2H4O2S',
    'mercaptoacetic acid': 'C2H4O2S',
    'cysteine': 'C3H7NO2S',
    'l-cysteine': 'C3H7NO2S',
    '1,3-benzenedithiol': 'C6H6S2',
    '1,4-benzenedithiol': 'C6H6S2',
    '1,2-benzenedithiol': 'C6H6S2',
}


def is_generic(abbreviation):
    return bool(GENERIC.fullmatch(norm(abbreviation).strip()))


def generic_spans(formula):
    """Find ambiguous S and generic thiol tokens in metal-first cluster notation.

    Keep S inside explicit organic fragments (e.g. (C8H9S)) and flat C/H
    compositions literal. Treat standalone S in metal-first expressions as
    a candidate, not as an automatic ligand. Never match Se, Si, Sn, etc.
    """
    if not re.match(r'\s*\[?\s*'+METAL+r'(?![a-z])', formula):
        return []
    outer = bool(re.match(r'\s*\[', formula))
    depths=[]; depth=0
    for ch in formula:
        depths.append(depth)
        if ch in '([': depth+=1
        elif ch in ')]': depth-=1
    base=1 if outer else 0
    bare_carbon = any(depths[m.start()] == base for m in re.finditer(r'C(?![a-z])',formula))
    spans=[]
    grouped_spans = []
    for g in re.finditer(r"\(\s*((?:SR|RS|RSH|HSR)[′’']*[0-9₀₁₂₃₄₅₆₇₈₉]+)\s*\)", formula):
        a,b=g.span(1)
        if depths[a]==base+1:
            grouped_spans.append((a,b,g.group(1)))
    token = re.compile(r"(?:RSH|HSR|SR|RS|SH|S)[′’']*(?![a-zA-Z′’'])")
    for m in token.finditer(formula):
        a,b=m.span(); t=m.group(); left=formula[:a].rstrip(); right=formula[b:].lstrip()
        grouped=(left.endswith('(') and right.startswith(')') and depths[a]==base+1)
        # A free-standing token must begin at a chemical boundary, not inside
        # an organic name or a larger abbreviation. CuSR and Au25SR18 supported.
        boundary=(not left or left[-1] in ')]' or bool(re.search(NUM+r'$',left)) or
                  bool(re.search(METAL+r'$',left)))
        if not grouped and not (depths[a]==base and boundary):
            continue
        if t=='S' and bare_carbon and not grouped:
            continue
        # Explicit atomic S followed by a number, group or end is a candidate.
        # Other elements immediately attached (e.g. SO4) are not single S.
        spans.append((a,b,t))
    return sorted(spans+grouped_spans)


def retain_generic_alias_formula(local, visual_quotes, caption, related):
    """Rescue old Step 6 results that treated R inside SR as a compound alias.

    Only reconstruct an unchanged, actually observed expression when every
    alias lies entirely in a recognized generic sulfur token. Real compound
    aliases (X, cluster 1, etc.) still go through original alias restoration.
    """
    if local['formula_status']!='NEEDS_FULLTEXT' or not local['formula_template'] or not local['unresolved_aliases']:
        return None
    aliases=local['unresolved_aliases']
    if any(a['kind']!='partial_formula' for a in aliases): return None
    mapping={a['placeholder']:a['term'] for a in aliases}
    template=local['formula_template']; parts=[]; positions=[]; end=0; pos=0
    for m in re.finditer(r'\{A\d+\}',template):
        if m.group() not in mapping: return None
        segment=template[end:m.start()]; term=mapping[m.group()]
        parts.extend([segment,term]); pos+=len(segment)
        positions.append((pos,pos+len(term))); pos+=len(term); end=m.end()
    parts.append(template[end:]); formula=''.join(parts)
    if len(positions)!=len(aliases): return None
    spans=generic_spans(formula)
    if not all(any(a<=lo<hi<=b for a,b,_ in spans) for lo,hi in positions): return None
    if any(compact(formula) in compact(x) for x in visual_quotes):
        return formula,'DIRECT_FORMULA'
    if any(compact(formula) in compact(x) for x in (caption,related)):
        return formula,'RESOLVED_LOCAL'
    return None


def complete_discovery(formula, discovery, split_charge, parse_formula, check):
    """Augment a syntactic discovery with mandatory generic sulfur candidates.

    Can rescue a failed discovery only if the remaining formula parses after
    temporary substitution. Original spelling, groups and counts are invariant.
    """
    spans=[]
    if discovery['status']=='IDENTIFIED':
        mapping={x['placeholder']:x['abbreviation'] for x in discovery['ligands']}
        template=discovery['template']; pos=0; cursor=0
        for m in re.finditer(r'\{L\d+\}',template):
            pos+=len(template[cursor:m.start()]); abbr=mapping[m.group()]
            spans.append((pos,pos+len(abbr),abbr)); pos+=len(abbr); cursor=m.end()
    special=generic_spans(formula)
    # A model may have labelled elemental S inside a fully specified organic
    # fragment or a flattened elemental formula as a ligand. It is not one.
    # Remove only those exact S spans outside the ambiguous-site grammar.
    valid_s={(a,b) for a,b,t in special if t=='S'}
    filtered=[x for x in spans if x[2]!='S' or (x[0],x[1]) in valid_s]
    removed_literal_s=(len(filtered)!=len(spans))
    spans=filtered
    if not special and not removed_literal_s:
        return discovery
    # Prefer the complete SR token over an LLM splitting it into R or S.
    for a,b,t in special:
        overlap=[x for x in spans if max(a,x[0])<min(b,x[1])]
        if any(x[0]<a or x[1]>b for x in overlap):
            # Conflicting tokenization cannot be repaired without changing the
            # reported chemistry. Stop rather than silently parsing as atoms.
            return {**discovery,'status':'UNRESOLVED','template':None,'ligands':[]}
        spans=[x for x in spans if x not in overlap]+[(a,b,t)]
    spans.sort(); parts=[]; ligands=[]; end=0
    for i,(a,b,t) in enumerate(spans,1):
        require(a>=end and formula[a:b]==t,'invalid discovery span')
        ph=f'{{L{i}}}'; parts.extend([formula[end:a],ph]); end=b
        ligands.append({'placeholder':ph,'abbreviation':t})
    parts.append(formula[end:]); template=''.join(parts)
    candidate={**discovery,'status':'IDENTIFIED','template':template,'ligands':ligands}
    if discovery['status']!='IDENTIFIED':
        try:
            check_formula=re.sub(r'\{L\d+\}','Cl',template)
            parse_formula(split_charge(check_formula)[0])
        except (ValueError,TypeError):
            return discovery
    check(candidate,{'formula':formula})
    return candidate


INDEX_ARRAY=arr({'type':'integer','minimum':1})
SPECIAL_SCHEMA=obj(resolutions=arr(obj(
    ligand_id=S, decision=enum('THIOLATE','ATOMIC_S','UNRESOLVED'),
    association=enum('EXPLICIT_DEFINITION','TARGET_SYNTHESIS','INFERRED','UNKNOWN'),
    full_name=NS, free_ligand_formula=NS, coordinated_fragment_formula=NS,
    hydrogen_loss={'anyOf':[{'type':'integer','minimum':0},{'type':'null'}]},
    identity_match_ids=INDEX_ARRAY, binding_match_ids=INDEX_ARRAY,
    state_match_ids=INDEX_ARRAY)))
SPECIAL_PROMPT=r'''You are an expert in thiol-protected metal nanocluster chemistry and mass
spectrometry. Resolve each candidate group of sulfur sites using the article.
The shared evidence table contains original page/text excerpts with match IDs.
Each entity has an allowed_match_ids list and members with their own formulas,
site placeholders, sample labels, context_id and allowed_match_ids. The
local_contexts table supplies the caption and related text for each
context_id. The local_evidence table supplies the original local excerpts
identified by each member's local_evidence_ids. Use full-text allowed_match_ids
for the final evidence selections.
A group is a proposed shared chemical identity, NOT an established equivalence.
For multiple members, return one CONFIRMED-compatible decision ONLY if the
same identity, actual chemical state and fragment composition are supported
for EVERY member. Verify the sample/synthesis/assignment of all members. If any
member may differ, the sample scope is unclear, or a shared decision is not
supported, return UNRESOLVED for the group. Python will separate the members.
A repeated sample name alone is not proof of identity. Do not merge different
SR, SR-prime, RS, or S notations, sample redefinitions, ligand exchange products,
mixed ligand systems, or differing protonation states without evidence.

S is a valid elemental symbol. Distinguish atomic/inorganic S from organic
thiolate shorthand. In Ag44S12(SR)30 the S and SR sites are separate. Never
expand S simply because a thiol reagent was used. Choose ATOMIC_S only when
inorganic sulfide or atomic sulfur is supported for the target site. Choose
THIOLATE for S only with an explicit shorthand definition or an author-stated
equivalence of the two notations. Otherwise choose UNRESOLVED; Python handles
literal elemental preservation separately. Do not use another SR site as proof
of the meaning of S. Respect the exact site in each reported formula.

If SR is not explicitly defined, actively connect the thiol reagent to the
actual target synthesis, ligand exchange, product assignment and thiolate
state. A general reagent list or an unrelated sample is insufficient.
EXPLICIT_DEFINITION means an author-defined notation; TARGET_SYNTHESIS means an
unambiguous target-product synthesis association; INFERRED is only a supported
indirect assignment; UNKNOWN means unresolved. S shorthand requires
EXPLICIT_DEFINITION. Never infer the number of lost protons from denticity.
Distinguish free thiol from bound thiolate. Ordinary singly deprotonated thiol
has hydrogen_loss=1; multiple losses require specific evidence. For an explicit
R structure (e.g. R = CH2CH2Ph), select the definition; the program computes
R+S without subtracting H again. A directly defined SR fragment may itself
establish the state. Do not guess structure, charge, mass or stoichiometry.
ATOMIC_S must not have an organic name or free ligand formula.

Select identity_match_ids for name/composition, binding_match_ids for the
association with ALL members' target formula or distinctive sample, and
state_match_ids for the actual thiolate or atomic state. Use only IDs allowed
for the current entity; choose enough evidence that each member has all the
necessary roles in its own allowed list. One excerpt may serve multiple roles.
Never reproduce, paraphrase or invent evidence text or page numbers. Return
exactly one result per ligand_id; unresolved decisions use null chemical fields
and empty arrays. Output only JSON satisfying the schema.'''.strip()


def _unresolved(lid, evidence=()):
    return dict(ligand_id=lid,status='UNRESOLVED',full_name=None,
                free_ligand_formula=None,coordinated_fragment_formula=None,
                ligand_type='unknown',denticity=None,evidence=list(evidence))


def _literal_present(text, value):
    return bool(value and re.search(r'(?<![A-Za-z0-9])'+r'\s*'.join(map(re.escape,compact(value)))+
                                    r'(?![A-Za-z0-9])',norm(text),re.I))


def _formula_present(text,value):
    # Chemical element symbols are case-sensitive.
    return bool(value and re.search(r'(?<![A-Za-z0-9])'+r'\s*'.join(map(re.escape,compact(value)))+
                                    r'(?![A-Za-z0-9])',norm(text)))



# S is an element symbol by default, but a metal-first shorthand may be
# ambiguous. Keep risk detection distinct from chemical confirmation. Do NOT
# use generic sulfur/sulfide words as organic-thiol signals.
ORGANIC_THIOL_CUE = re.compile(
    r'\b(?:[\w-]*thiol(?:ate|s|ates)?|mercapto[\w-]*|[\w-]*mercaptan|'
    r'thiophenol|sulfhydryl|glutathione|captopril|cysteine|'
    r'thioctic\s+acid|lipoic\s+acid|disulfide|disulphide)\b', re.I)
ATOMIC_S_CUE = re.compile(
    r'\b(?:sulfid(?:e|o)s?|sulphid(?:e|o)s?|inorganic\s+sul(?:f|ph)ur|'
    r'atomic\s+sul(?:f|ph)ur|sul(?:f|ph)ur\s+atoms?|'
    r'sul(?:f|ph)ide\s+ions?)\b', re.I)
# 'Sulfur atoms bind to Au' by itself does not distinguish an organic
# thiolate from inorganic sulfur. Stronger, target-specific wording is needed.
ATOMIC_S_EXPLICIT_CONTEXT = re.compile(
    r'\b(?:inorganic\s+sul(?:f|ph)ur|atomic\s+sul(?:f|ph)ur|'
    r'(?:bare|unligated)\s+sul(?:f|ph)ur|sulfido|sulphido|'
    r'(?:metal|silver|gold|copper|inorganic)\s+sul(?:f|ph)ide|'
    r'sul(?:f|ph)ide\s+(?:core|ions?|atoms?|sulfur|sulphur|sites?))\b', re.I)
S_DEFINITION = re.compile(
    r'(?<![A-Za-z0-9])S\s*(?:=|represents?\b|denotes?\b|stands\s+for\b|'
    r'is\s+(?:defined\s+as|(?:an?\s+)?abbreviation\s+for)\b|'
    r'is\s+(?=(?:an?\s+)?(?:atomic|inorganic|sulfid|sulphid|sulfur|sulphur|thiol)))'
    r'\s*(?=([^.;\n]{1,180}))')
SR_NOTATION = re.compile(r'(?<![A-Za-z])(?:SR|RS)(?:[′’\']*)(?![A-Za-z])')
NOTATION_CUE = re.compile(r'\b(?:abbreviat\w*|denot\w*|written\s+as|hereafter|'
                          r'equivalent|same\s+composition|shorthand)\b', re.I)


def _definition_role(tail):
    """Only evidence signals; not a final chemistry decision.

    Isolate the actual definition clause. In 'S = sulfide, whereas SR =
    thiolate', the separate SR definition must not contaminate the S role.
    """
    head=re.split(r'[,;]|\b(?:whereas|while|but)\b|\band\s+(?=(?:SR|RS|S)\s*(?:=|denotes?\b|represents?\b))',tail,maxsplit=1,flags=re.I)[0].strip()
    inorganic=re.match(r'(?:an?\s+|the\s+)?(?:atomic\s+|inorganic\s+)?'
                        r'(?:sulfid(?:e|o)|sulphid(?:e|o)|sulfur|sulphur)(?![A-Za-z])',head,re.I)
    if inorganic and not ORGANIC_THIOL_CUE.search(head) and not re.search(r'[- ]containing',head,re.I):
        # Sulfide ligand is an inorganic sulfur species; generic "sulfur
        # ligands" without an atomic specification remains ambiguous.
        if not re.search(r'\bligands?\b',head,re.I) or re.search(r'\b(?:sulfid(?:e|o)|sulphid(?:e|o)|atomic|inorganic)\b',head,re.I):
            return 'ATOMIC_DEFINITION'
    if ORGANIC_THIOL_CUE.search(head) or SR_NOTATION.search(head) or re.match(r'C\d+[^,;\s]*S\d*',head):
        return 'ORGANIC_DEFINITION'
    if re.search(r'\b(?:organic|ligands?|shorthand)\b',head,re.I):
        return 'POSSIBLE_S_DEFINITION'
    # Ignore numeric/physical parameter definitions of S; unknown chemical
    # shorthand is a risk, not a reason to expand S.
    if re.fullmatch(r'[A-Z][A-Za-z0-9′’\']{0,18}\s*\)?',head):
        return 'POSSIBLE_S_DEFINITION'
    return None


def _anchored_text(text, formula, labels, radius=650):
    for value in [formula]+list(labels):
        if not value: continue
        pattern=r'(?<![A-Za-z0-9])'+r'\s*'.join(map(re.escape,compact(value)))+r'(?![A-Za-z0-9])'
        for m in re.finditer(pattern,text,0 if value==formula else re.I):
            yield text[max(0,m.start()-radius):m.end()+radius]


def assess_s_context(entity, streams):
    """Scan full text, not only top-k. Signals demand review, not substitution.

    An unrelated thiol used somewhere in the paper is deliberately a weak risk
    signal, not a proof of identity. Empty/unreadable PDF text is not evidence
    of absence. No mass/LLM assumption is used to turn a risk into confirmation.
    """
    occurrence=entity['occurrences'][0]; formula=entity['formulas'][0]
    labels=sample_anchor_labels(occurrence.get('labels',[]),formula)
    signals=[]; seen=set(); flags=set(); readable=False
    def add(flag, text, source, page=None):
        flags.add(flag)
        excerpt=text[:500].strip(); key=(flag,page,excerpt)
        if key not in seen and sum(x['signal']==flag for x in signals)<6:
            seen.add(key); signals.append({'signal':flag,'source':source,'page':page,'text':excerpt})
    local_sources=[(k,occurrence.get(k,'')) for k in ('caption','related_text')]
    for ev in occurrence.get('local_evidence',[]):
        if ev.get('source') in ('caption','related_text'):
            local_sources.append(('local_evidence',ev.get('text','')))
    for source,raw in local_sources:
        if not isinstance(raw,str) or not raw.strip(): continue
        text=norm(raw)
        # Caption/related text is local evidence but may mention other panels;
        # it is a risk signal only, never an assignment of the S site.
        for m in ORGANIC_THIOL_CUE.finditer(text):
            add('LOCAL_ORGANIC_THIOL_CONTEXT',text[max(0,m.start()-170):m.end()+170],source)
        for snippet in _anchored_text(text,formula,labels):
            if ATOMIC_S_CUE.search(snippet): add('TARGET_ATOMIC_CONTEXT',snippet,source)
            if NOTATION_CUE.search(snippet): add('TARGET_NOTATION_CONTEXT',snippet,source)
        for m in S_DEFINITION.finditer(text):
            role=_definition_role(m.group(1))
            if role: add(role,m.group()+m.group(1),source)
    for stream in streams:
        raw=stream.get('text','')
        if not isinstance(raw,str) or not raw.strip(): continue
        text=norm(raw); readable=readable or bool(re.search(r'[A-Za-z]{3}',text))
        page=stream.get('page'); region=str(stream.get('region',''))
        # Avoid using clearly identified references as synthesis evidence.
        if re.search(r'\breferences?\b|bibliograph',region,re.I): continue
        for m in S_DEFINITION.finditer(text):
            role=_definition_role(m.group(1))
            if role: add(role,m.group()+m.group(1),'fulltext',page)
        for snippet in _anchored_text(text,formula,labels):
            if ORGANIC_THIOL_CUE.search(snippet) or SR_NOTATION.search(snippet):
                add('TARGET_ORGANIC_CONTEXT',snippet,'fulltext',page)
            if NOTATION_CUE.search(snippet):
                add('TARGET_NOTATION_CONTEXT',snippet,'fulltext',page)
            if ATOMIC_S_CUE.search(snippet):
                add('TARGET_ATOMIC_CONTEXT',snippet,'fulltext',page)
        # Unscoped synthesis is a warning that S may be a shorthand; not a
        # mapping of reagent to the target sample.
        for m in ORGANIC_THIOL_CUE.finditer(text):
            near=text[max(0,m.start()-200):m.end()+200]
            if SYNTHESIS_CUES.search(near):
                add('PAPER_THIOL_SYNTHESIS_CONTEXT',near,'fulltext',page)
    risk_flags={'ORGANIC_DEFINITION','POSSIBLE_S_DEFINITION','LOCAL_ORGANIC_THIOL_CONTEXT',
                'TARGET_ORGANIC_CONTEXT','TARGET_NOTATION_CONTEXT','PAPER_THIOL_SYNTHESIS_CONTEXT'}
    # If a document was not readable, absence of matches proves nothing.
    if not readable: flags.add('FULLTEXT_UNAVAILABLE')
    # Multiple S sites can have different chemical meanings, so do not make a
    # global site decision without explicit scope. They can still be literal
    # if no organic/notation risk exists.
    if sum(t=='S' for _,_,t in generic_spans(formula))>1: flags.add('MULTIPLE_S_SITES')
    return {'fulltext_readable':readable,'flags':sorted(flags),'signals':signals,
            'organic_or_notation_risk':bool(flags & risk_flags) or not readable,
            'has_atomic_context':bool(flags & {'ATOMIC_DEFINITION','TARGET_ATOMIC_CONTEXT'}),
            'conflicting_definitions':{'ATOMIC_DEFINITION','ORGANIC_DEFINITION'}<=flags}


def sulfur_candidates(entity, attempts, parse_formula, hill):
    """Return hypotheses for mass auditing only; never used to restore S."""
    rows={}
    def add(formula,origin,**extra):
        if not formula: return
        try:
            counts=parse_formula(formula)
            if not counts.get('S',0): return
            f=hill(counts)
        except (ValueError,TypeError): return
        if f not in rows: rows[f]={'fragment_formula':f,'origins':[],**extra}
        if origin not in rows[f]['origins']: rows[f]['origins'].append(origin)
    add('S','LITERAL_ELEMENT_SYMBOL')
    for attempt in attempts:
        raw=attempt.get('decision') or {}; row=attempt.get('result') or {}
        if raw.get('decision')=='THIOLATE':
            add(raw.get('coordinated_fragment_formula'),'UNVERIFIED_MODEL_PROPOSAL')
            free=raw.get('free_ligand_formula')
            loss=raw.get('hydrogen_loss')
            if free and type(loss) is int and loss>0:
                try:
                    counts=parse_formula(free)
                    if counts.get('H',0)>=loss and counts.get('S',0):
                        counts['H']-=loss
                        if not counts['H']: del counts['H']
                        add(hill(counts),'UNVERIFIED_MODEL_FREE_MINUS_H')
                except (ValueError,TypeError): pass
        if row.get('status')=='CONFIRMED':
            add(row.get('coordinated_fragment_formula'),'MODEL_ROUND_ACCEPTED_BEFORE_FINAL_ROLE_CHECK')
        for match in attempt.get('matches',[]):
            text=match['text']
            for counts in explicit_fragment_definitions(text,'S',parse_formula):
                add(hill(counts),'POSSIBLE_EXPLICIT_FRAGMENT',page=match['page'])
            # Known mono-sulfur names from actually retrieved text give a
            # possible one-H-loss candidate, never an automatic assignment.
            for name,free in THIOL_REFERENCE.items():
                if not _literal_present(text,name): continue
                counts=parse_formula(free)
                if counts.get('S')!=1 or counts.get('H',0)<1: continue
                counts['H']-=1
                if not counts['H']: del counts['H']
                add(hill(counts),'RETRIEVED_NAME_ONE_H_LOSS_HYPOTHESIS',name=name,page=match['page'])
    # Keep the literal and confirmed hypotheses first; cap only diagnostic output.
    return sorted(rows.values(),key=lambda r:(0 if r['fragment_formula']=='S' else 1 if 'MODEL_ROUND_ACCEPTED_BEFORE_FINAL_ROLE_CHECK' in r['origins'] else 2))[:12]


def finalize_sulfur_role(entity, best, attempts, context, parse_formula, hill):
    """Four S states. Literal preservation is not confirmed chemistry."""
    row=deepcopy(best or _unresolved(entity['ligand_id']))
    status=row.get('status'); fragment=row.get('coordinated_fragment_formula')
    reason=attempts[-1]['reason'] if attempts else 'no_positive_role_evidence'
    # A direct definition opposing the accepted role cannot be ignored just
    # because another selected passage mentions sulfur chemistry. When the
    # paper uses inconsistent notation, require a matching explicit definition
    # in the same selected passage as a distinctive sample label.
    flags=set(context['flags']); role_conflict=False
    desired=('ATOMIC_DEFINITION' if fragment=='S' else 'ORGANIC_DEFINITION')
    opposite=('ORGANIC_DEFINITION' if fragment=='S' else 'ATOMIC_DEFINITION')
    if status=='CONFIRMED' and fragment and (opposite in flags or context['conflicting_definitions']):
        labels=sample_anchor_labels(entity['occurrences'][0].get('labels',[]),entity['formulas'][0])
        scoped=False
        for ev in row.get('evidence',[]):
            text=norm(ev['text'])
            defs={_definition_role(m.group(1)) for m in S_DEFINITION.finditer(text)}
            if desired in defs and opposite not in defs and any(_literal_present(text,label) for label in labels):
                scoped=True; break
        if not scoped:
            row=_unresolved(entity['ligand_id'],row.get('evidence',[]))
            status='UNRESOLVED'; fragment=None; role_conflict=True
            reason='opposing_s_definition_without_explicit_sample_scope'
    if status=='CONFIRMED' and fragment=='S':
        role='ATOMIC_S_CONFIRMED'; reason='verified_atomic_s_assignment'
    elif status=='CONFIRMED' and fragment and fragment!='S':
        role='THIOLATE_CONFIRMED'; reason='verified_s_shorthand_and_fragment'
    elif context['organic_or_notation_risk'] or status=='INFERRED' or role_conflict:
        role='AMBIGUOUS_S'
        row=_unresolved(entity['ligand_id'],row.get('evidence',[]))
    else:
        role='ATOMIC_S_LITERAL'
        row=dict(ligand_id=entity['ligand_id'],status='LITERAL',full_name=None,
                 free_ligand_formula=None,coordinated_fragment_formula='S',
                 ligand_type='unknown',denticity=None,evidence=row.get('evidence',[]))
        reason='literal_element_symbol_no_detected_shorthand_risk'
    row['sulfur_status']=role
    # Existing consumers can keep using ligand_id/placeholders. Scientific
    # ligand counts must exclude atom sites and separate ambiguous sites.
    row['is_ligand']=True if role=='THIOLATE_CONFIRMED' else None if role=='AMBIGUOUS_S' else False
    row['entity_role']='THIOLATE_LIGAND' if row['is_ligand'] is True else 'AMBIGUOUS_S' if row['is_ligand'] is None else 'ATOMIC_S'
    row['sulfur_assessment']={'status':role,'reason':reason,
        'original_formula':entity['formulas'][0],
        'placeholder':entity['occurrences'][0].get('placeholder'),
        'context':context,'candidate_fragments':sulfur_candidates(entity,attempts,parse_formula,hill),
        'independently_confirmed':role in ('ATOMIC_S_CONFIRMED','THIOLATE_CONFIRMED')}
    return row

def sample_anchor_labels(labels, formula):
    """Filter formula-only, peak-coordinate and generic plotting labels."""
    out=[]
    for value in labels:
        if not isinstance(value,str) or len(value.strip())<4:
            continue
        reduced=compact(value).replace(compact(formula),'')
        if not reduced or re.fullmatch(r'[\d.,:+\-()\[\]m/z]+',reduced,re.I):
            continue
        if re.fullmatch(r'(?:experimental|simulated|calculated|theoretical|reference|observed|measured)(?:spectrum|trace)?',reduced,re.I):
            continue
        if value not in out: out.append(value)
    return out


def build_entity(streams, abbreviation, formula, occurrence, *, context=650, limit=24):
    matches=retrieve_thiol_context(streams,abbreviation,formula,sample_anchor_labels(occurrence['labels'],formula),context=context,limit=limit)
    return [{**m,'match_id':i} for i,m in enumerate(matches,1)]


# Only conventional, unambiguous condensed organic groups. Their substitution
# is restricted to an explicitly defined R expression, not arbitrary PDF text.
_CONDENSED_GROUPS = {'Ph':'(C6H5)', 'Bn':'(C7H7)', 'Me':'(CH3)',
                     'Et':'(C2H5)', 'Cy':'(C6H11)', 'tBu':'(C4H9)',
                     'nBu':'(C4H9)', 'iPr':'(C3H7)'}
_ORGANIC_ELEMENTS = set('C H N O S P F Cl Br I B Si Se'.split())


def explicit_fragment_definitions(text, abbreviation, parse_formula):
    """Recover a directly defined elemental/condensed SR or R composition.

    R = CH2CH2Ph yields C8H9S for SR. R means the substituent, so do NOT
    subtract H from it again. The binding decision remains sample-specific.
    Only bounded, complete simple expressions are supported; unknown
    shorthand is not guessed. Return all unique composition candidates.
    """
    abbr=norm(abbreviation).strip()
    definitions=[(abbr,False)]
    if re.fullmatch(r"(?:SR|RS)[′’']*[0-9]*",abbr):
        suffix=abbr[2:]
        definitions.append(('R'+suffix,True))
    results=[]
    for symbol,is_r in definitions:
        pat=re.compile(r'(?<![A-Za-z0-9])'+re.escape(symbol)+
            r'\s*(?:=|denotes?\b|represents?\b|stands\s+for\b)\s*'
            r'([A-Za-z][A-Za-z0-9]*(?:\([A-Za-z0-9]+\)[0-9]*)*)'
            r'(?=\s*(?:[,.;:)\]]|\(|$))')
        for match in pat.finditer(norm(text)):
            expression=match.group(1)
            expanded=re.sub('|'.join(map(re.escape,_CONDENSED_GROUPS)),
                            lambda m:_CONDENSED_GROUPS[m.group()],expression)
            try: counts=parse_formula(expanded)
            except (ValueError,TypeError): continue
            if not set(counts)<=_ORGANIC_ELEMENTS or not counts.get('C',0):
                continue
            if is_r: counts['S']=counts.get('S',0)+1
            if not counts.get('S',0): continue
            if counts not in results: results.append(counts)
    return results


def materialize(result, entity, parse_formula, hill):
    """Derive composition in Python from role-selected source excerpts.

    The semantic association is still supplied by the LLM. Literal and
    stoichiometric checks are guardrails, not proof of scientific accuracy.
    """
    lid=entity['ligand_id']; by_id={m['match_id']:m for m in entity['matches']}
    roles=[result[k] for k in ('identity_match_ids','binding_match_ids','state_match_ids')]
    require(all(x in by_id for ids in roles for x in ids),f'{lid}: foreign thiol evidence ID')
    evidence=[{'page':by_id[i]['page'],'text':by_id[i]['text']} for i in dict.fromkeys(x for ids in roles for x in ids)]
    def fail(reason): return _unresolved(lid,evidence),reason
    decision=result['decision']; assoc=result['association']; abbr=entity['abbreviation']
    if decision=='UNRESOLVED' or assoc=='UNKNOWN': return fail('semantic_assignment_unresolved')
    identity,binding,state=['\n'.join(by_id[x]['text'] for x in ids) for ids in roles]
    if not binding or not state: return fail('missing_binding_or_state_evidence')
    formula=entity['formulas'][0]
    labels=entity['occurrences'][0]['labels']
    distinctive=sample_anchor_labels(labels,formula)
    label_hit=any(_literal_present(binding,x) for x in distinctive)
    # At least one original sample/formula anchor, not just a reagent name.
    if not (_formula_present(binding,formula) or label_hit):
        return fail('no_target_anchor_in_binding_evidence')
    if entity.get('shared_formula_ambiguous') and not label_hit:
        return fail('same_formula_multiple_sample_contexts_no_distinct_anchor')
    if decision=='ATOMIC_S':
        # Atomic sulfur must be connected to the target in the state evidence,
        # or explicitly defined by notation, not just mentioned elsewhere.
        direct_atomic=any(_definition_role(m.group(1))=='ATOMIC_DEFINITION'
                          for m in S_DEFINITION.finditer(state))
        anchored_atomic=any(ATOMIC_S_EXPLICIT_CONTEXT.search(x)
                            for x in _anchored_text(state,formula,distinctive))
        if abbr!='S' or assoc=='INFERRED' or not (direct_atomic or anchored_atomic):
            return fail('atomic_s_not_explicitly_supported_for_target')
        if sum(t=='S' for _,_,t in generic_spans(formula))>1 and not direct_atomic:
            return fail('multiple_s_sites_require_explicit_site_definition')
        return dict(ligand_id=lid,status='CONFIRMED',full_name=None,free_ligand_formula=None,
                    coordinated_fragment_formula='S',ligand_type='unknown',denticity=None,evidence=evidence),'atomic_s_preserved'
    if not identity: return fail('missing_identity_evidence')
    if abbr=='S':
        # Require actual notation evidence: either a direct S definition or a
        # passage explicitly equating the S and SR spellings of this formula.
        joined=binding+'\n'+state
        direct=any(_definition_role(m.group(1)) in ('ORGANIC_DEFINITION','POSSIBLE_S_DEFINITION')
                   for m in S_DEFINITION.finditer(joined))
        explicit_equivalence=False
        for a,b,t in generic_spans(formula):
            if t!='S': continue
            if formula[:a].rstrip().endswith('(') and formula[b:].lstrip().startswith(')'):
                alternate=formula[:a]+'SR'+formula[b:]
            else:
                alternate=formula[:a]+'(SR)'+formula[b:]
            if (_formula_present(joined,formula) and _formula_present(joined,alternate) and
                re.search(r'\b(?:abbreviat\w*|denot\w*|written\s+as|hereafter|equivalent|same\s+composition)\b',joined,re.I)):
                explicit_equivalence=True
        if assoc!='EXPLICIT_DEFINITION' or not (direct or explicit_equivalence):
            return fail('S_shorthand_requires_explicit_definition')
        if sum(t=='S' for _,_,t in generic_spans(formula))>1 and not direct:
            return fail('multiple_s_sites_require_explicit_site_definition')
    direct_counts=explicit_fragment_definitions(identity+'\n'+state,abbr,parse_formula)
    all_counts=explicit_fragment_definitions('\n'.join(m['text'] for m in entity['matches']),abbr,parse_formula)
    if len(direct_counts)>1 or (len(all_counts)>1 and not label_hit):
        return fail('conflicting_explicit_R_or_ligand_definitions')
    direct_composition=direct_counts[0] if direct_counts else None
    state_supported=bool(re.search(r'\b(?:thiolate\w*|deprotonat\w*|thiol\s*[- ]?ate)\b',state,re.I))
    if not state_supported and not (direct_composition and assoc=='EXPLICIT_DEFINITION'):
        return fail('thiolate_state_not_supported')
    name=result['full_name']; free=result['free_ligand_formula']; frag=result['coordinated_fragment_formula']; loss=result['hydrogen_loss']
    known=THIOL_REFERENCE.get(re.sub(r'\s+',' ',norm(name or '').strip()).casefold())
    if name and not _literal_present(identity,name):
        return fail('chemical_name_not_in_identity_evidence')
    if known and free and parse_formula(known)!=parse_formula(free):
        return fail('free_formula_conflicts_with_reference')
    free=known or free
    explicit_free=bool(free and _formula_present(identity,free))
    explicit_frag=bool(frag and _formula_present(identity+'\n'+state,frag))
    if direct_composition:
        if frag and parse_formula(frag)!=direct_composition:
            return fail('fragment_conflicts_with_explicit_R_definition')
        frag=hill(direct_composition); explicit_frag=True
    if loss is not None and free:
        counts=parse_formula(free)
        if loss<1 or loss>counts.get('H',0) or not counts.get('S',0):
            return fail('invalid_thiolate_hydrogen_loss')
        if counts.get('S',0)>1 and not explicit_frag and not re.search(r'\b(?:mono|di|tri|tetra|singly|doubly|triply|once|twice|one|two|three|four|[1234])[- ]?\s*(?:deprotonat\w*|protons?|hydrogens?|thiolate)\b',state,re.I):
            return fail('multiple_sulfur_sites_require_explicit_proton_loss')
        # Extra proton losses need explicit evidence or a printed fragment.
        if loss>1 and not explicit_frag and not re.search(r'\b(?:di|tri|tetra|doubly|triply|twice|two|three|four|[234])[- ]?\s*(?:deprotonat\w*|protons?|hydrogens?)\b',state,re.I):
            return fail('multiple_hydrogen_loss_not_supported')
        counts['H']-=loss
        if not counts['H']: del counts['H']
        if frag and parse_formula(frag)!=counts:
            return fail('coordinated_formula_conflicts_with_hydrogen_loss')
        frag=hill(counts)
    elif not explicit_frag:
        return fail('no_deterministic_fragment_or_explicit_composition')
    if not frag or not parse_formula(frag).get('S',0): return fail('missing_sulfur_in_fragment')
    if abbr=='S' and not parse_formula(frag).get('C',0):
        return fail('S_thiolate_candidate_has_no_organic_carbon')
    # A novel model-only name-to-formula conversion is not promoted to confirmed.
    supported_composition=bool(known or explicit_free or explicit_frag)
    if explicit_frag and free and not (known or explicit_free):
        free=None  # fragment definition is not evidence for an unverified free ligand formula
    status='CONFIRMED' if supported_composition and assoc in ('EXPLICIT_DEFINITION','TARGET_SYNTHESIS') else 'INFERRED'
    return dict(ligand_id=lid,status=status,full_name=name,free_ligand_formula=free,
                coordinated_fragment_formula=frag,ligand_type='X-type' if loss==1 else 'unknown',
                denticity=None,evidence=evidence),'thiolate_'+status.lower()


# Candidate scopes are conservative; neither an equal formula nor an equal
# abbreviation is an identity proof. Model decisions for a shared candidate
# are accepted only after all original members are validated separately.
SPECIAL_BATCH_SIZE=8
SPECIAL_BATCH_CHAR_BUDGET=90000
SPECIAL_GROUP_MAX_MEMBERS=32


def explicit_sample_anchors(occurrence, formula):
    """Extract explicit sample IDs from the object's own labels only.

    Do not search a whole caption for a sample ID: the caption may describe
    several traces/panels. Preserve case-insensitive label identity, but do
    not equate distinct sample labels, generic plotting labels, or formulas.
    """
    anchors=set()
    pattern=re.compile(r'\b(?:sample|cluster|compound|complex|species|product|batch|fraction|material)\s*[-:#]?\s*(?:[A-Za-z](?:[0-9]+)?|[0-9]+[A-Za-z]?)\b',re.I)
    for label in sample_anchor_labels(occurrence.get('labels',[]),formula):
        for m in pattern.finditer(norm(label)):
            anchors.add(re.sub(r'[\s:#-]+','',m.group()).casefold())
    return tuple(sorted(anchors))


def _trace_scope(occurrence):
    oid=occurrence['object_id']
    # main/trace_1/peak_2 and main/trace_1 belong to the same trace. Never
    # assume different traces or insets of the same figure are the same sample.
    trace=re.sub(r'/peak_[^/]+$','',oid)
    return (occurrence['spectrum_id'],trace)


def candidate_groups(entities, streams, parse_formula):
    """Propose deduplication only in a plausible shared chemical scope.

    Cross-spectrum grouping needs an explicit sample anchor, an explicit
    article-wide definition, or a common single named thiol synthesis
    candidate. The latter is provisional and must pass every member check.
    Otherwise attempt grouping only inside one trace. S can
    share a decision only at an equivalent reported formula/placeholder site;
    never collapse distinct S roles or a repeated generic token in one formula.
    All grouped candidates remain provisional until independent validation.
    """
    buckets={}; global_defs={}
    # A single, shared named precursor is a useful grouping hypothesis even
    # without an explicit SR equation or image sample label. Do not infer it
    # merely from a reagents list. A second named thiol, ligand exchange or
    # explicit mixed-ligand text disables this cross-spectrum candidate path.
    names=set(); synthesis_matches=set(); competing=False
    name_re=re.compile(r'(?<![A-Za-z0-9])(?:'+ '|'.join(re.escape(n) for n in sorted(THIOL_REFERENCE,key=len,reverse=True))+r')(?![A-Za-z0-9])',re.I)
    for st in streams:
        if re.search(r'\breferences?\b|bibliograph',str(st.get('region','')),re.I): continue
        text=norm(st.get('text',''))
        if re.search(r'\b(?:ligand[- ]exchange|mixed[- ]ligands?|mixed[- ]thiols?)\b',text,re.I): competing=True
        for m in name_re.finditer(text):
            names.add(m.group().casefold())
            near=text[max(0,m.start()-250):m.end()+250]
            if SYNTHESIS_CUES.search(near): synthesis_matches.add(m.group().casefold())
    single_synthesis=next(iter(names)) if len(names)==1 and names==synthesis_matches and not competing else None
    for entity in entities:
        abbr=entity['abbreviation']; f=entity['formulas'][0]; o=entity['occurrences'][0]
        anchors=explicit_sample_anchors(o,f)
        # Explicit paper-wide notation is uncommon. Treat even this as a
        # provisional group, not automatic chemistry; local redefinitions
        # detected by the model/member validation cause a split.
        if abbr not in global_defs:
            hits=[]; all_defs=[]
            for st in streams:
                text=norm(st.get('text',''))
                if re.search(r'\breferences?\b|bibliograph',str(st.get('region','')),re.I): continue
                defs=explicit_fragment_definitions(text,abbr,parse_formula)
                all_defs.extend(x for x in defs if x not in all_defs)
                if defs and re.search(r'\b(?:throughout (?:this|the) (?:work|article|paper|study)|in (?:all|every) (?:samples?|clusters?|species|cases)|unless otherwise stated)\b',text,re.I):
                    hits.extend(x for x in defs if x not in hits)
            global_defs[abbr]=len(hits)==len(all_defs)==1
        if len(anchors)==1:
            scope=('sample',anchors[0])
        elif len(anchors)>1:
            scope=('ambiguous_object',o['spectrum_id'],o['object_id'])
        elif global_defs[abbr] and abbr!='S' and not entity.get('shared_formula_ambiguous'):
            scope=('explicit_article_notation',)
        elif abbr!='S' and single_synthesis and not entity.get('shared_formula_ambiguous') and any(
                _literal_present(m['text'],single_synthesis) and SYNTHESIS_CUES.search(m['text'])
                for m in entity.get('matches',[])):
            scope=('single_named_synthesis_candidate',single_synthesis)
        else:
            scope=('trace',*_trace_scope(o))
        site=()
        if abbr=='S' or sum(norm(t)==norm(abbr) for _,_,t in generic_spans(f))>1:
            site=(f,o.get('placeholder'))
        # Separate symbol spellings including SR-prime and positional indices.
        key=(abbr,scope,site)
        buckets.setdefault(key,[]).append(entity)
    return [values[i:i+SPECIAL_GROUP_MAX_MEMBERS] for values in buckets.values()
            for i in range(0,len(values),SPECIAL_GROUP_MAX_MEMBERS)]


def _group_entity(members):
    table,maps=shared_match_table(members)
    rows=[]
    for e,m in zip(members,maps):
        o=e['occurrences'][0]
        # Preserve the local contexts once in the wire context table. Actual
        # source excerpts in evidence are kept exact and page-grounded.
        rows.append({'member_id':e['ligand_id'],'formula':e['formulas'][0],
                     'spectrum_id':o['spectrum_id'],'object_id':o['object_id'],
                     'placeholder':o.get('placeholder'),'labels':o.get('labels',[]),
                     'shared_formula_ambiguous':bool(e.get('shared_formula_ambiguous')),
                     'caption':o.get('caption',''),'related_text':o.get('related_text',''),
                     'local_evidence':o.get('local_evidence',[]),
                     'allowed_match_ids':list(dict.fromkeys(m.values()))})
    return {'ligand_id':members[0]['ligand_id'],'abbreviation':members[0]['abbreviation'],
            'members':rows,'matches':table}


def _wire_batch(groups):
    table,maps=shared_match_table(groups); contexts=[]; context_ids={}; wire=[]; local_evidence=[]; local_ids={}
    for group,mapping in zip(groups,maps):
        members=[]
        for row in group['members']:
            r=dict(row)
            c={'caption':r.pop('caption'),'related_text':r.pop('related_text')}
            refs=[]
            for ev in r.pop('local_evidence'):
                key=json.dumps(ev,ensure_ascii=False,sort_keys=True)
                if key not in local_ids:
                    local_ids[key]=len(local_evidence)+1
                    local_evidence.append({'local_evidence_id':local_ids[key],**ev})
                refs.append(local_ids[key])
            r['local_evidence_ids']=list(dict.fromkeys(refs))
            key=json.dumps(c,ensure_ascii=False,sort_keys=True)
            if key not in context_ids:
                context_ids[key]=len(contexts)+1
                contexts.append({'context_id':context_ids[key],**c})
            r['context_id']=context_ids[key]
            r['allowed_match_ids']=list(dict.fromkeys(mapping[x] for x in r['allowed_match_ids']))
            members.append(r)
        wire.append({'ligand_id':group['ligand_id'],'abbreviation':group['abbreviation'],
                     'members':members,'allowed_match_ids':list(dict.fromkeys(mapping.values()))})
    return {'entities':wire,'evidence':table,'local_contexts':contexts,'local_evidence':local_evidence},maps


_ROLE_FIELDS=('identity_match_ids','binding_match_ids','state_match_ids')


def _group_member_results(raw,group,members,parse_formula,hill):
    """Validate provenance and chemistry independently at every original site.

    Each member may cite ONLY its own retrieved evidence, not an excerpt
    offered exclusively to a different member. Grouped inferred results are
    not propagated. If one member fails, the whole proposed group is split.
    """
    by_id={m['match_id']:m for m in group['matches']}
    invalid=any(x not in by_id for field in _ROLE_FIELDS for x in raw[field])
    results=[]
    for member,view in zip(members,group['members']):
        lid=member['ligand_id']; allowed=set(view['allowed_match_ids'])
        r=deepcopy(raw); r['ligand_id']=lid
        for field in _ROLE_FIELDS: r[field]=[x for x in r[field] if x in allowed]
        # Local allowed evidence is retained in full for conflict checks.
        e={**member,'matches':[by_id[x] for x in view['allowed_match_ids']]}
        try:
            if invalid: raise ValueError('foreign group evidence ID')
            for field in ('free_ligand_formula','coordinated_fragment_formula'):
                if r[field] is not None: parse_formula(r[field])
            row,reason=materialize(r,e,parse_formula,hill)
        except (ValueError,TypeError,KeyError,RecursionError) as exc:
            row,reason=_unresolved(lid),'invalid_member_result: '+str(exc)
        results.append((row,reason,r,e['matches']))
    # Independent checks above also guard against a group-wide composition
    # derived from conflicting explicit R definitions. Require identical
    # resulting chemistry, not merely an equal elemental mass.
    def chemistry(r):
        return tuple(r.get(k) for k in ('full_name','free_ligand_formula',
                     'coordinated_fragment_formula','ligand_type','denticity'))
    accepted=all(r[0]['status']=='CONFIRMED' for r in results) and len({chemistry(r[0]) for r in results})==1
    return results,accepted


def _group_batches(groups):
    """Bound batch request size without discarding evidence or members."""
    batch=[]
    for group in groups:
        trial=batch+[group]
        payload,_=_wire_batch([x[0] for x in trial])
        size=len(json.dumps(payload,ensure_ascii=False,separators=(',',':')))
        if batch and (len(trial)>SPECIAL_BATCH_SIZE or size>SPECIAL_BATCH_CHAR_BUDGET):
            yield batch; batch=[group]
        else: batch=trial
    if batch: yield batch


def resolve_special(root, entities, streams, llm, parse_formula, hill, overwrite=False):
    """Article-level candidate grouping, batched first pass, isolated retry.

    The public result is keyed by original occurrence ID. A confirmed shared
    group carries a canonical shared_resolution_id for Step 8 deduplication.
    S sites retain their independent role/assessment/mass provenance.
    """
    root=Path(root); final={}; audit=[]; sulfur_audit=[]; group_audit=[]
    attempts={e['ligand_id']:[] for e in entities}; best={}; contexts={}; shared={}
    calls_before=len(getattr(llm,'calls',[]))
    group_requests=0; cache_hits=0; api_groups=0; shared_saved=0
    memo={}; final_cache_paths={}; individual_cache_hits=0
    source_key=digest(streams) if entities else None
    def with_matches(e,round_no):
        if round_no==1 and 'matches' in e: return e
        context,limit=(650,24) if round_no==1 else (1200,36)
        f=e['formulas'][0]; o=e['occurrences'][0]
        key=(e['abbreviation'],f,tuple(sample_anchor_labels(o.get('labels',[]),f)),context,limit)
        if key not in memo: memo[key]=build_entity(streams,e['abbreviation'],f,o,context=context,limit=limit)
        return {**e,'matches':memo[key]}
    def rank(row):
        return ({'UNRESOLVED':0,'INFERRED':1,'LITERAL':2,'CONFIRMED':3}.get(row['status'],0),len(row.get('evidence',[])))
    def final_role(e,row,all_attempts):
        lid=e['ligand_id']
        return finalize_sulfur_role(e,row,all_attempts,contexts[lid],parse_formula,hill) if lid in contexts else row
    def record(e,item,round_no,group_id,accepted):
        row,reason,raw,matches=item; lid=e['ligand_id']
        if not accepted:
            row=_unresolved(lid,row.get('evidence',[])); reason='shared_group_not_unanimously_supported: '+reason
        attempt={'round':round_no,'group_id':group_id,'matches':matches,'decision':raw,'result':row,'reason':reason}
        attempts[lid].append(attempt)
        candidate=final_role(e,row,attempts[lid])
        previous=best.get(lid)
        if previous is None or rank(candidate)>rank(previous): best[lid]=candidate
        return candidate
    def process(groups,round_no):
        nonlocal group_requests,cache_hits,api_groups,shared_saved
        pending=[]; splits=[]
        def apply(members,group,raw,key,path,cache_hit):
            nonlocal shared_saved
            results,all_confirmed=_group_member_results(raw,group,members,parse_formula,hill)
            # A sulfur role that fails its independent conflict checks cannot
            # make a group confirmed even if the initial materialize succeeded.
            if all_confirmed:
                for e,(row,reason,r,matches) in zip(members,results):
                    if e['ligand_id'] in contexts:
                        trial=attempts[e['ligand_id']]+[{'decision':r,'result':row,'matches':matches,'reason':reason}]
                        if final_role(e,row,trial)['status']!='CONFIRMED': all_confirmed=False; break
            accepted=len(members)==1 or all_confirmed
            group_id=group['ligand_id']
            if len(members)>1 and not accepted:
                splits.extend(members)
            for e,item in zip(members,results):
                current=record(e,item,round_no,group_id,accepted)
                if all_confirmed and len(members)>1 and current['status']=='CONFIRMED':
                    shared[e['ligand_id']]=group_id
            if all_confirmed:
                if not cache_hit: save_cache(path,key,raw)
                shared_saved+=len(members)-1
            group_audit.append({'round':round_no,'group_id':group_id,'abbreviation':group['abbreviation'],
                'member_ids':[e['ligand_id'] for e in members],'cache_hit':cache_hit,
                'accepted_shared':len(members)>1 and all_confirmed,
                'split_required':len(members)>1 and not accepted,'members':group['members'],
                'decision':raw,'match_count':len(group['matches'])})
        for original in groups:
            members=[with_matches(e,round_no) for e in original]
            group=_group_entity(members)
            key=digest('thiol-article-group-v3',SPECIAL_PROMPT,SPECIAL_SCHEMA,llm.signature,source_key,group)
            path=root/'_cache_thiol_group'/f'{key}.json'
            def check_one(data):
                validate_schema({'resolutions':[data]},SPECIAL_SCHEMA)
                require(data['ligand_id']==group['ligand_id'],'thiol cache ID mismatch')
            raw=None if overwrite else cached(path,key,check_one)
            if raw is not None:
                _,ok=_group_member_results(raw,group,members,parse_formula,hill)
                if ok:
                    cache_hits+=1; apply(members,group,raw,key,path,True); continue
            if not group['matches']:
                for e in members:
                    record(e,(_unresolved(e['ligand_id']),'no_fulltext_matches',None,[]),round_no,group['ligand_id'],True)
                if len(members)>1: splits.extend(members)
                group_audit.append({'round':round_no,'group_id':group['ligand_id'],'member_ids':[e['ligand_id'] for e in members],
                                    'accepted_shared':False,'split_required':len(members)>1,'reason':'no_fulltext_matches'})
                continue
            pending.append((group,members,key,path))
        for batch in _group_batches(pending):
            payload,maps=_wire_batch([x[0] for x in batch]); ids={x[0]['ligand_id'] for x in batch}
            def check(data):
                validate_schema(data,SPECIAL_SCHEMA)
                returned=[r['ligand_id'] for r in data['resolutions']]
                require(len(returned)==len(ids) and set(returned)==ids,'missing/duplicate/foreign thiol IDs')
            data=llm.call(SPECIAL_PROMPT,payload,SPECIAL_SCHEMA,check)
            group_requests+=1; api_groups+=len(batch)
            lookup={r['ligand_id']:r for r in data['resolutions']}
            for (group,members,key,path),mapping in zip(batch,maps):
                raw=deepcopy(lookup[group['ligand_id']]); reverse={v:k for k,v in mapping.items()}
                invalid_base=max(mapping,default=0)+1
                for field in _ROLE_FIELDS: raw[field]=[reverse.get(v,invalid_base+v) for v in raw[field]]
                apply(members,group,raw,key,path,False)
            write_json(root/'thiol_group_resolution_diagnostics.json',{'groups':group_audit})
        return splits
    # Keep S's no-risk literal fast path. It needs neither grouping nor a
    # model request, but still emits a per-position provenance row.
    need=[]
    for e in entities:
        lid=e['ligand_id']
        if e['abbreviation']=='S':
            ctx=contexts[lid]=assess_s_context(e,streams)
            if not ctx['organic_or_notation_risk'] and not ctx['has_atomic_context']:
                best[lid]=final_role(e,None,[]); continue
        # Confirmed individual fallback rows have a stable final cache. This
        # avoids repeating a failed grouping attempt on every resumed run.
        key=digest('thiol-confirmed-individual-v3',SPECIAL_PROMPT,SPECIAL_SCHEMA,llm.signature,source_key,e)
        path=root/'_cache_thiol_final'/f'{key}.json'
        final_cache_paths[lid]=(path,key)
        def validate_final(data):
            r=data['row']
            require(r['ligand_id']==lid and r['status']=='CONFIRMED' and 'shared_resolution_id' not in r,'invalid individual thiol cache')
            require(bool(r['evidence']) and bool(r['coordinated_fragment_formula']),'missing cached fragment/evidence')
            require(all(any(st.get('page')==ev['page'] and quote_in(st['text'],ev['text']) for st in streams) for ev in r['evidence']),'cached evidence not present in current article')
            parse_formula(r['coordinated_fragment_formula'])
            if r['free_ligand_formula']: parse_formula(r['free_ligand_formula'])
            require(isinstance(data['attempts'],list),'invalid cached audit')
            if e['abbreviation']=='S':
                require(r['sulfur_status'] in ('ATOMIC_S_CONFIRMED','THIOLATE_CONFIRMED'),'invalid cached S role')
        prior=None if overwrite else cached(path,key,validate_final)
        if prior is not None:
            best[lid]=prior['row']; attempts[lid]=prior['attempts']; individual_cache_hits+=1; continue
        need.append(e)
    proposed=candidate_groups(need,streams,parse_formula)
    def fit_group(members):
        payload,_=_wire_batch([_group_entity([with_matches(e,1) for e in members])])
        size=len(json.dumps(payload,ensure_ascii=False,separators=(',',':')))
        if len(members)>1 and size>SPECIAL_BATCH_CHAR_BUDGET:
            mid=len(members)//2
            return fit_group(members[:mid])+fit_group(members[mid:])
        return [members]
    initial=[g for members in proposed for g in fit_group(members)]
    process(initial,1)
    # Only unresolved/inferred original members are reviewed. Failed grouped
    # proposals are automatically split; never reuse a partially valid shared
    # result. The retry is batched too, not one API call per peak.
    retry=[[e] for e in need if best.get(e['ligand_id'],{}).get('status')!='CONFIRMED']
    process(retry,2)
    for e in entities:
        lid=e['ligand_id']; row=best.get(lid) or _unresolved(lid)
        if lid in contexts:
            # Add hypotheses from both rounds to the chosen site's diagnostic
            # without changing the selected chemistry or its role.
            row=deepcopy(row)
            row['sulfur_assessment']['candidate_fragments']=sulfur_candidates(e,attempts[lid],parse_formula,hill)
            sulfur_audit.append({'ligand_id':lid,'occurrences':e['occurrences'],**row['sulfur_assessment']})
            print(f"[STEP 8][S-ROLE] {lid}: {row['sulfur_status']}",flush=True)
        if lid in shared and row['status']=='CONFIRMED': row['shared_resolution_id']=shared[lid]
        final[lid]=row
        if lid in final_cache_paths and lid not in shared and row['status']=='CONFIRMED':
            path,key=final_cache_paths[lid]; save_cache(path,key,{'row':row,'attempts':attempts[lid]})
        audit.append({'ligand_id':lid,'abbreviation':e['abbreviation'],'occurrences':e['occurrences'],
                      'attempts':attempts[lid],'final_result':row})
    # Union supporting evidence on the canonical ligand record. Each member's
    # own evidence remains in its audit. S is deliberately not canonicalized
    # as its assessment and theoretical mass hypotheses are site-specific.
    for lid,canonical in shared.items():
        if lid!=canonical and final[lid]['status']=='CONFIRMED' and final[canonical]['status']=='CONFIRMED' and 'sulfur_status' not in final[canonical]:
            for ev in final[lid]['evidence']:
                if ev not in final[canonical]['evidence']: final[canonical]['evidence'].append(ev)
    write_json(root/'thiol_resolution_diagnostics.json',{'ligands':audit})
    write_json(root/'sulfur_role_diagnostics.json',{'sulfur_sites':sulfur_audit})
    write_json(root/'thiol_group_resolution_diagnostics.json',{'groups':group_audit,
        'statistics':{'original_sites':len(entities),'first_round_candidate_groups':len(initial),
                      'literal_no_api':len(entities)-len(need)-individual_cache_hits,'individual_cache_hits':individual_cache_hits,'second_round_sites':len(retry),
                      'api_batch_calls':group_requests,'api_groups':api_groups,'confirmed_group_cache_hits':cache_hits,
                      'confirmed_shared_sites_saved':shared_saved,
                      'llm_attempt_records':len(getattr(llm,'calls',[]))-calls_before}})
    print(f'[STEP 8][THIOL GROUPS] sites={len(entities)} | first_groups={len(initial)} | retry_sites={len(retry)} | api_batches={group_requests} | cache_hits={cache_hits+individual_cache_hits} | shared_sites_saved={shared_saved}',flush=True)
    return final

# === Step 8: alias, ligand and elemental composition restoration ===
ALIAS_STAGE='formula_restored_information.json'
LIGAND_STAGE='ligand_restored_information.json'
ALIAS_RESULT=obj(entity_id=S,status=enum('CONFIRMED','UNRESOLVED'),replacement=NS,evidence=arr(obj(page={'type':'integer','minimum':1},text=S)))
ALIAS_SCHEMA=obj(resolutions=arr(ALIAS_RESULT))
ALIAS_PROMPT=r'''
你是金属团簇及化学文献解析专家。输入为整篇文献去重后的化合物代称、其出现位置、局部证据及全文检索片段。
只还原化合物代称，不解析配体。whole_compound 返回该代称明确对应的完整组成表达式，允许保留配体缩写和原始电荷。
partial_formula 仅返回占位符所代表的组成片段，不返回整条峰分子式，不添加电荷、反离子或改变已知片段。
例如 [X(C60)4]3- 中 X=Ag29(BDT)12，只返回 Ag29(BDT)12。不得根据质量、相似峰位或化学常识猜测。
必须核对代称定义与全部 occurrences 的语义一致性。若同名代称在不同上下文中有不同含义，或缺乏明确定义，返回 UNRESOLVED。
CONFIRMED 必须给出从 matches 中逐字摘录的原文及页码；UNRESOLVED 的 replacement=null,evidence=[]。
每个 entity_id 恰好输出一条结果，不能添加其他 ID。只输出合法 JSON，遵循附加 Schema，不输出 Markdown。
'''.strip()

DISCOVERY_SCHEMA=obj(resolutions=arr(obj(formula_id=S,status=enum('IDENTIFIED','UNRESOLVED'),template=NS,ligands=arr(obj(placeholder=S,abbreviation=S)))))
DISCOVERY_PROMPT=r'''
你负责从已还原的金属团簇组成表达式识别尚未展开的配体缩写。不是还原配体含义的阶段。
每个 formula_id 对应一个原始组成表达式。保持全部原始组成、数字、括号、电荷不变；将每个配体缩写出现位置替换成唯一占位符 {L1}、{L2} ...，并在 ligands 中记录原始缩写。
必须识别括号内及括号外的配体缩写，例如 Au25(PET)18 -> Au25({L1})18；Au25BT18 -> Au25{L1}18。
HT、BDT、PET、PPh3 等必须作为整体，不得拆成元素或同位素。PPh3 中的 3 是缩写的一部分。
不要将明确的元素组成片段（如 C8H9S、Cl、H、C60）强制识别为缩写。不要将化合物代称当配体。
SR、RS、SR′、RSH、HSR、SH 作为完整通用符号保留，不得把 SR 拆为 S 和 R。单独 S 保留原元素，程序随后对可疑位置专项判断，绝不直接推断为硫醇配体。
如原式已为明确元素组成，template=原始式，ligands=[]；仍为 IDENTIFIED。无法确定时 UNRESOLVED,template=null,ligands=[]。
不改变或展开任何缩写，不猜化学式。每个 formula_id 恰好一条，严格 JSON Schema。
'''.strip()
LIGAND_SCHEMA=obj(resolutions=arr(obj(ligand_id=S,status=enum('CONFIRMED','INFERRED','UNRESOLVED'),full_name=NS,free_ligand_formula=NS,coordinated_fragment_formula=NS,ligand_type=enum('X-type','L-type','mixed X/L-type','unknown'),denticity={'anyOf':[{'type':'integer','minimum':1},{'type':'null'}]},evidence=arr(obj(page={'type':'integer','minimum':1},text=S)))))
# Model-facing evidence references are deliberately separate from the public
# result schema. Python materializes actual source excerpts from match IDs.
LIGAND_ID_SCHEMA = obj(resolutions=arr(obj(
    ligand_id=S, status=enum('CONFIRMED','INFERRED','UNRESOLVED'),
    full_name=NS, free_ligand_formula=NS, coordinated_fragment_formula=NS,
    ligand_type=enum('X-type','L-type','mixed X/L-type','unknown'),
    denticity={'anyOf':[{'type':'integer','minimum':1},{'type':'null'}]},
    identity_match_ids=arr({'type':'integer','minimum':1}),
    state_match_ids=arr({'type':'integer','minimum':1}))))
LIGAND_PROMPT=r'''
You are an expert in metal nanocluster chemistry, coordination chemistry and
mass spectrometry. Resolve each ligand or attached molecule across ALL reported compositions and
occurrence scopes supplied for that identity. The shared evidence table contains
integer match_id, page and exact source text. Each entity has allowed_match_ids;
only select IDs from its own allowed list. The same excerpt may support multiple
entities. Never treat equal abbreviation spelling as proof of equal chemistry if
its identity or protonation state differs among samples; in that case mark it
UNRESOLVED rather than assign one fragment to conflicting occurrences.

Actively interpret explicit definitions, names, synthesis and product assignments,
including H-L = name, name (L), L = name, and name-capped/protected clusters.
An explicit printed elemental formula is not required if the chemical name and
actual chemical state uniquely establish the composition. A name alone does not
establish a deprotonation state. Distinguish a free ligand from the actual fragment
represented by the abbreviation in the reported composition.
For example, a confirmed benzene dithiolate has free formula C6H6S2 and fragment
C6H4S2 only if both thiol groups are deprotonated; do not infer hydrogen loss from
denticity alone. Neutral phosphines, neutral host molecules and noncovalent adducts
can retain their free composition. A molecule attached through noncovalent
interactions does not need to be a coordinating ligand. Do not invent a denticity,
formal charge, proton loss or direct metal coordination for such a molecule.
Use ligand_type=unknown and denticity=null when these are not established.
Both formula fields must contain only elemental composition, without charge or
unresolved ligand abbreviations, or null when uncertain.

Select identity_match_ids for chemical name/identity and state_match_ids for the
actual composition or chemical state of the same species. The same match may
support both roles if appropriate. Select only IDs present in this entity's allowed_match_ids. Never reproduce, paraphrase or invent source text or page numbers.
A CONFIRMED result requires a nonempty coordinated_fragment_formula and both
nonempty evidence arrays. A confirmed neutral attached molecule may use the
passage assigning it to the target adduct as state evidence when its unchanged
composition follows unambiguously. If only the identity is established, keep the
supported name/free formula and mark UNRESOLVED, not CONFIRMED. INFERRED is
reserved for unambiguous conventional assignments that lack full article support;
do not guess unfamiliar abbreviations. INFERRED requires a fragment formula.
Conflicting identities or uncertain chemical states must be UNRESOLVED. Do not
use evidence about other unrelated samples. Return exactly one result per
ligand_id. Return only JSON conforming to the supplied schema.
'''.strip()


def normalize_fulltext_result(r, entity, tag):
    """Repair citation formatting, or conservatively withhold unsupported claims."""
    before=deepcopy(r); reasons=[]; evidence=[]; missing=False
    for quote in r['evidence']:
        found=recover_quote(quote,entity['matches'])
        if found is None:
            missing=True; reasons.append('unsupported_quote')
        else:
            if found!=quote: reasons.append('normalized_quote_or_page')
            if found not in evidence: evidence.append(found)
    r['evidence']=evidence
    if tag=='aliases':
        if r['status']=='CONFIRMED' and (missing or not evidence or not r['replacement'] or not any(compact(r['replacement']) in compact(q['text']) for q in evidence)):
            r.update(status='UNRESOLVED',replacement=None,evidence=[])
            reasons.append('alias_not_supported_by_verified_evidence')
    elif tag=='ligands':
        if missing or (r['status']=='CONFIRMED' and (not evidence or not r['coordinated_fragment_formula'])) or (r['status']=='INFERRED' and not r['coordinated_fragment_formula']):
            # Do not retain unsupported chemical fields or convert them to INFERRED.
            r.update(status='UNRESOLVED',full_name=None,free_ligand_formula=None,
                     coordinated_fragment_formula=None,ligand_type='unknown',denticity=None,evidence=evidence)
            reasons.append('ligand_not_supported_by_verified_evidence')
    if r!=before:
        return {'original':before,'normalized':deepcopy(r),'reasons':reasons}
    return None

def materialize_ligand_ids(raw, entity):
    """Convert local match IDs to canonical evidence; isolate semantic failures.

    Valid IDs establish provenance, not scientific entailment. The model still
    judges identity and state. Unsupported chemistry is never promoted merely
    because a source excerpt exists.
    """
    matches={m['match_id']:m for m in entity['matches']}
    roles={}; reasons=[]
    for role in ('identity_match_ids','state_match_ids'):
        ids=list(dict.fromkeys(raw[role]))
        invalid=[i for i in ids if i not in matches]
        roles[role]=[i for i in ids if i in matches]
        if invalid:
            reasons.append(f'{role}: invalid IDs {invalid}')
    selected=list(dict.fromkeys(roles['identity_match_ids']+roles['state_match_ids']))
    evidence=[]
    for i in selected:
        m=matches[i]
        ev={'page':m['page'],'text':m['text']}
        if ev not in evidence: evidence.append(ev)
    result={k:deepcopy(v) for k,v in raw.items() if k not in roles}
    result['evidence']=evidence
    for field in ('free_ligand_formula','coordinated_fragment_formula'):
        value=result[field]
        if value is not None:
            try:
                parse_neutral(value)
            except (ValueError, TypeError, RecursionError) as exc:
                result[field]=None
                reasons.append(f'{field}: invalid composition ({exc})')
    identity_ok=bool(roles['identity_match_ids']) and not any(
        x.startswith('identity_match_ids:') for x in reasons)
    state_ok=bool(roles['state_match_ids']) and not any(
        x.startswith('state_match_ids:') for x in reasons)
    if result['status']=='CONFIRMED':
        if not identity_ok: reasons.append('missing_or_invalid_identity_evidence')
        if not state_ok: reasons.append('missing_or_invalid_state_evidence')
        if not result['coordinated_fragment_formula']: reasons.append('missing_fragment')
        if reasons: result['status']='UNRESOLVED'
    elif result['status']=='INFERRED':
        if not result['coordinated_fragment_formula']: reasons.append('missing_fragment')
        if reasons: result['status']='UNRESOLVED'
    if result['status']=='UNRESOLVED':
        # Retain supported partial identity, not unsupported composition/state.
        if not identity_ok:
            result['full_name']=None; result['free_ligand_formula']=None
        result['coordinated_fragment_formula']=None
        result['ligand_type']='unknown'; result['denticity']=None
    return result, {'ligand_id':raw['ligand_id'],'abbreviation':entity['abbreviation'],
                    'original':deepcopy(raw),'normalized':deepcopy(result),
                    'selected_match_ids':roles,'reasons':reasons}


def resolve_numbered_ligands(root,tag,rows,prompt,llm,overwrite=False):
    """Share exact excerpts in API payloads; cache independently per identity.

    The request-level IDs are mapped back to the entity-local IDs before
    validation. A missing/invalid field only downgrades that ligand. Only
    confirmed rows are persisted for independent reuse on subsequent runs.
    """
    out={}; pending=[]; events=[]
    for e in rows:
        numbered={**e,'matches':[dict(m,match_id=j) for j,m in enumerate(
            [m for m in e['matches'] if type(m.get('page')) is int and m['page']>=1
             and isinstance(m.get('text'),str) and m['text'].strip()],1)]}
        # Stable per-entity content key, independent of the batch position or
        # other ligands being retried. Do not include the API key.
        key=digest(VERSION,'ordinary-ligand-shared-v2',prompt,LIGAND_ID_SCHEMA,
                   llm.signature,numbered)
        path=root/'_cache_ligand_entity'/f'{key}.json'
        def check_one(data):
            validate_schema({'resolutions':[data]},LIGAND_ID_SCHEMA)
            require(data['ligand_id']==numbered['ligand_id'],'ligand cache ID mismatch')
        raw=None if overwrite else cached(path,key,check_one)
        if raw is not None:
            r,event=materialize_ligand_ids(raw,numbered)
            if r['status']=='CONFIRMED':
                ligand_check(r,numbered); out[r['ligand_id']]=r
                events.append({**event,'cache_hit':True}); continue
        pending.append((numbered,key,path))
    for i,items in enumerate(batched(pending),1):
        batch=[e for e,_,_ in items]
        evidence,maps=shared_match_table(batch)
        wire=[{**{k:v for k,v in e.items() if k!='matches'},
               'allowed_match_ids':list(dict.fromkeys(m.values()))}
              for e,m in zip(batch,maps)]
        payload={'entities':wire,'evidence':evidence}
        def check(data):
            validate_schema(data,LIGAND_ID_SCHEMA); check_ids(data,batch,'ligand_id')
        raw=llm.call(prompt,payload,LIGAND_ID_SCHEMA,check)
        lookup={r['ligand_id']:r for r in raw['resolutions']}
        batch_events=[]
        for (e,key,path),mapping in zip(items,maps):
            r=deepcopy(lookup[e['ligand_id']]); reverse={v:k for k,v in mapping.items()}
            # Invalid global IDs become out-of-range local IDs. This preserves
            # the downgrade semantics even if an ID belongs to another entity.
            invalid_base=max(mapping,default=0)+1
            for field in ('identity_match_ids','state_match_ids'):
                r[field]=[reverse.get(v,invalid_base+v) for v in r[field]]
            result,event=materialize_ligand_ids(r,e)
            ligand_check(result,e); validate_schema({'resolutions':[result]},LIGAND_SCHEMA)
            if result['status']=='CONFIRMED': save_cache(path,key,r)
            out[result['ligand_id']]=result
            batch_events.append({**event,'cache_hit':False,'request_result':lookup[e['ligand_id']]})
            if event['reasons']:
                print(f"[STEP 8][EVIDENCE] {event['abbreviation']}: {result['status']}; " + ', '.join(event['reasons']),flush=True)
        events.extend(batch_events)
        write_json(root/f'_evidence_audit_{tag}_{i:03d}.json',
                   {'evidence_mode':'SHARED_MATCH_IDS','entities':batch,
                    'request_evidence':evidence,'request_entities':wire,'events':batch_events})
    write_json(root/f'_evidence_audit_{tag}_summary.json',{'events':events,
        'total_entities':len(rows),'cache_hits':len(rows)-len(pending),'api_entities':len(pending)})
    return out


def resolve_batches(root,tag,rows,key,prompt,schema,check,llm,overwrite=False):
    if tag in ('ligands','ligands_retry'):
        return resolve_numbered_ligands(root,tag,rows,prompt,llm,overwrite)
    return shared_resolve_batches(root,tag,rows,key,prompt,schema,check,llm,overwrite,
        normalize=normalize_fulltext_result if tag in ('aliases','ligands') else None)


def alias_check(r,e):
    check_quotes(r,e)
    if r['status']=='CONFIRMED':
        require(r['replacement'] and r['evidence'],'confirmed alias missing value/evidence')
        require(not re.search(r'\{A\d+\}',r['replacement']),'alias placeholder in replacement')
        require(any(compact(r['replacement']) in compact(ev['text']) for ev in r['evidence']),'replacement not present in quoted text')
        if e['kind']=='partial_formula': require(not re.search(r'[+\-−⁺⁻]$',r['replacement']),'partial alias cannot introduce charge')
    else: require(r['replacement'] is None and not r['evidence'],'unresolved alias cannot be filled')


def discovery_check(r,e):
    if r['status']=='UNRESOLVED':
        require(r['template'] is None and not r['ligands'],'invalid unresolved ligand discovery'); return
    template=r['template']; require(template is not None,'missing template')
    names=[x['placeholder'] for x in r['ligands']]
    require(names==[f'{{L{i}}}' for i in range(1,len(names)+1)],'invalid ligand placeholders')
    require(set(re.findall(r'\{L\d+\}',template))==set(names),'template placeholder mismatch')
    reconstruction=template
    for l in r['ligands']:
        require(template.count(l['placeholder'])==1,'duplicated ligand placeholder')
        reconstruction=reconstruction.replace(l['placeholder'],l['abbreviation'])
    require(reconstruction==e['formula'],'ligand discovery changed original formula')



def _single_formula_group(text):
    """True only when one outer bracket pair encloses the whole expression."""
    text=text.strip(); opens={'(':')','[':']','{':'}'}
    if not text or text[0] not in opens: return False
    stack=[]
    for i,ch in enumerate(text):
        if ch in opens: stack.append(opens[ch])
        elif ch in opens.values():
            if not stack or stack.pop()!=ch: return False
            if not stack and i!=len(text)-1: return False
    return not stack


def substitute_confirmed_alias(template, alias, replacement):
    """Restore a single alias without changing its stoichiometric boundary.

    A partial alias denotes ONE fragment, not the sum over its multiplicity.
    Cu2{A1}2 with L=C10H16O6N3S must become Cu2(C10H16O6N3S)2,
    never Cu2C10H16O6N3S2. Preserve whole-compound and unmultiplied
    metal-core aliases. The evidence/chemistry decision is unchanged.
    """
    ph=alias['placeholder']
    require(template.count(ph)==1,'alias template must contain the placeholder exactly once')
    require(isinstance(replacement,str) and bool(replacement.strip()),'empty confirmed alias')
    replacement=replacement.strip()
    if alias['kind']!='partial_formula':
        return template.replace(ph,replacement,1)
    left,right=template.split(ph,1)
    # Existing parentheses already bind a following subscript to the whole
    # fragment. Do not introduce a second, redundant pair.
    already_grouped=bool(re.search(r'\(\s*$',left) and re.match(r'\s*\)',right))
    if already_grouped:
        if replacement.startswith('(') and _single_formula_group(replacement):
            replacement=replacement[1:-1]
    else:
        multiplied=bool(re.match(r'\s*[0-9₀₁₂₃₄₅₆₇₈₉]',right))
        # A single literal atom with a count, e.g. X=Au in X2, needs no
        # parentheses. An explicit L alias denotes the original fragment unit.
        is_ligand_symbol=compact(alias.get('term',''))=='L'
        is_single_atom=bool(re.fullmatch(r'[A-Z][a-z]?',replacement)) and replacement in ELEMENTS
        if (is_ligand_symbol or (multiplied and not is_single_atom)) and not _single_formula_group(replacement):
            replacement='('+replacement+')'
    return left+replacement+right


def format_charged_grouped(neutral, charge):
    """Keep ligand groups in the primary charged composition field."""
    if not charge: return None
    core=neutral if neutral.startswith('[') and _single_formula_group(neutral) else '['+neutral+']'
    return core+(str(abs(charge)) if abs(charge)!=1 else '')+('+' if charge>0 else '-')


def ligand_check(r,e):
    check_quotes(r,e)
    if r['status']=='CONFIRMED': require(r['evidence'] and r['coordinated_fragment_formula'],'confirmed ligand missing evidence/fragment')
    if r['status']=='INFERRED': require(r['coordinated_fragment_formula'],'inferred ligand missing fragment')
    for name in ('free_ligand_formula','coordinated_fragment_formula'):
        if r[name] is not None: parse_neutral(norm(r[name]))

# Deterministic elemental parser, derived from the original Step 8 recursive parser.
# D/T are deliberately not treated as implicit elements: HT/BDT must never silently parse.
ELEMENTS=set('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og'.split())

def add_counts(a,b,n=1):
    for k,v in b.items(): a[k]=a.get(k,0)+n*v


def parse_neutral(text):
    text=compact(text); i=0; opens={'(':')','[':']','{':'}'}
    def number():
        nonlocal i
        m=re.match(r'\d+',text[i:]); n=int(m.group()) if m else 1
        if m: i+=len(m.group())
        require(n>0,'nonpositive atom/group count'); return n
    def sequence(stop=None):
        nonlocal i
        out={}
        while i<len(text) and text[i]!=stop:
            c=text[i]
            if c in opens:
                i+=1; v=sequence(opens[c]); require(i<len(text) and text[i]==opens[c],'unclosed formula group'); i+=1
                add_counts(out,v,number())
            else:
                m=re.match(r'[A-Z][a-z]?',text[i:]); require(m is not None,'invalid formula token: '+text[i:])
                el=m.group(); require(el in ELEMENTS,'unresolved/non-element token: '+el); i+=len(el)
                add_counts(out,{el:1},number())
        require(bool(out),'empty composition'); return out
    result={}
    # Dot-separated solvate formulae: explicit component multiplier is supported.
    for part in re.split(r'[·⋅.]',text):
        require(bool(part),'empty formula component'); original=text; text=part; i=0
        multiplier=number(); values=sequence(); require(i==len(text),'unparsed formula suffix'); add_counts(result,values,multiplier)
        text=original
    return result


def split_formula_charge(raw):
    # Preserve superscript charge before NFKC erases the distinction from atom counts.
    s=re.sub(r'\s+','',raw).replace('−','-').replace('–','-')
    m=re.search(r'([⁰¹²³⁴⁵⁶⁷⁸⁹]*)([⁺⁻])$',s)
    if m: return compact(s[:m.start()]),(int(norm(m[1])) if m[1] else 1)*(1 if m[2]=='⁺' else -1)
    s=compact(s)
    m=re.search(r'\^(\d*)([+-])$',s) or re.search(r'(?<=\])(\d*)([+-])$',s)
    if m: return s[:m.start()],int(m[1] or '1')*(1 if m[2]=='+' else -1)
    m=re.search(r'([+-])(\d+)$',s)
    if m: return s[:m.start()],int(m[2])*(1 if m[1]=='+' else -1)
    if s.endswith(('+','-')):
        # NH4+ -> NH4, +1; Fe3+ without bracket can be ambiguous.
        require(not re.fullmatch(r'[A-Z][a-z]?\d+[+-]',s),'ambiguous unbracketed monatomic charge')
        return s[:-1],1 if s[-1]=='+' else -1
    return s,None


def hill(counts):
    order=(['C']+(['H'] if 'H' in counts else [])+sorted(k for k in counts if k not in ('C','H'))) if 'C' in counts else sorted(counts)
    return ''.join(k+(str(counts[k]) if counts[k]!=1 else '') for k in order)


def elemental(formula,discovery,ligand_rows,allow_inferred=False):
    # Keep old fields and add explicit role provenance. LITERAL is a reported
    # elemental reading, not a confirmed structure and not an inferred ligand.
    out={'status':'UNRESOLVED','expanded_formula':None,'elemental_formula':None,
         'flat_elemental_formula':None,'element_counts':None,'charge':None,
         'charged_formula':None,'flat_charged_formula':None,'reason':None,'sulfur_assessments':[]}
    if not formula: out['status']='NOT_APPLICABLE'; return out
    if discovery['status']!='IDENTIFIED': out['reason']='Ligand discovery unresolved'; return out
    template=discovery['template']; statuses=[]; literal=False
    # Collect role metadata even when another ligand makes composition unresolved.
    for l in discovery['ligands']:
        r=ligand_rows[l['placeholder']] if l['placeholder'] in ligand_rows else ligand_rows[l['abbreviation']]
        if l['abbreviation']=='S' and r.get('sulfur_status'):
            out['sulfur_assessments'].append({'placeholder':l['placeholder'],
                'ligand_id':r.get('ligand_id'),'status':r['sulfur_status'],
                'reason':r.get('sulfur_assessment',{}).get('reason'),
                'independently_confirmed':r.get('sulfur_assessment',{}).get('independently_confirmed',False)})
    for l in discovery['ligands']:
        r=ligand_rows[l['placeholder']] if l['placeholder'] in ligand_rows else ligand_rows[l['abbreviation']]
        role=r.get('sulfur_status')
        if role=='AMBIGUOUS_S':
            out['reason']='Ambiguous sulfur symbol S: atomic sulfur vs thiolate shorthand'; return out
        if r['status']=='UNRESOLVED':
            out['reason']='Ligand resolution failed: '+l['abbreviation']; return out
        if r['status']=='INFERRED' and not allow_inferred:
            out['reason']='Inferred ligand not approved: '+l['abbreviation']; return out
        if r['status']=='LITERAL':
            if not (l['abbreviation']=='S' and role=='ATOMIC_S_LITERAL' and r['coordinated_fragment_formula']=='S'):
                out['reason']='Invalid literal sulfur row'; return out
            literal=True
        elif r['status'] not in ('CONFIRMED','INFERRED'):
            out['reason']='Unexpected ligand status: '+str(r['status']); return out
        if not r['coordinated_fragment_formula']:
            out['reason']='Missing coordinated ligand formula: '+l['abbreviation']; return out
        statuses.append(r['status'])
        # Preserve Mx(L1)y(L2)z grouping. Atomic sulfur is S, not (S).
        placeholder=l['placeholder']; fragment=('S' if l['abbreviation']=='S' and r['coordinated_fragment_formula']=='S'
                        else '('+r['coordinated_fragment_formula']+')')
        wrapped='('+placeholder+')'
        template=template.replace(wrapped,fragment) if wrapped in template else template.replace(placeholder,fragment)
    try:
        neutral,charge=split_formula_charge(template); counts=parse_neutral(neutral); f=hill(counts)
        status='INFERRED' if 'INFERRED' in statuses else 'LITERAL' if literal else 'RESTORED'
        out.update(status=status,expanded_formula=template,elemental_formula=neutral,
                   flat_elemental_formula=f,element_counts=counts,charge=charge,
                   charged_formula=format_charged_grouped(neutral,charge),
                   flat_charged_formula=format_charged_grouped(f,charge),
                   reason='S retained as printed; sulfur identity not independently confirmed' if literal else None)
    except (ValueError,TypeError) as exc: out['reason']=str(exc)
    return out


# Exact isotope masses, the most abundant naturally occurring isotope of each
# element, from RDKit 2025.09.4's periodic-table data. Embedded so the existing
# SpecExtra environment does not need a new dependency. Elements without a
# tabulated natural-abundance isotope are deliberately unavailable.
MONOISOTOPIC_MASS = {'H': 1.007825032,
 'He': 4.002603254,
 'Li': 7.01600455,
 'Be': 9.0121822,
 'B': 11.0093054,
 'C': 12.0,
 'N': 14.003074,
 'O': 15.99491462,
 'F': 18.99840322,
 'Ne': 19.99244018,
 'Na': 22.98976928,
 'Mg': 23.9850417,
 'Al': 26.98153863,
 'Si': 27.97692653,
 'P': 30.97376163,
 'S': 31.972071,
 'Cl': 34.96885268,
 'Ar': 39.96238312,
 'K': 38.96370668,
 'Ca': 39.96259098,
 'Sc': 44.9559119,
 'Ti': 47.9479463,
 'V': 50.9439595,
 'Cr': 51.9405075,
 'Mn': 54.9380451,
 'Fe': 55.9349375,
 'Co': 58.933195,
 'Ni': 57.9353429,
 'Cu': 62.9295975,
 'Zn': 63.9291422,
 'Ga': 68.9255736,
 'Ge': 73.9211778,
 'As': 74.9215965,
 'Se': 79.9165213,
 'Br': 78.9183371,
 'Kr': 83.911507,
 'Rb': 84.91178974,
 'Sr': 87.9056121,
 'Y': 88.9058483,
 'Zr': 89.9047044,
 'Nb': 92.9063781,
 'Mo': 97.9054082,
 'Ru': 101.9043493,
 'Rh': 102.905504,
 'Pd': 105.903486,
 'Ag': 106.905097,
 'Cd': 113.9033585,
 'In': 114.903878,
 'Sn': 119.9021947,
 'Sb': 120.9038157,
 'Te': 129.9062244,
 'I': 126.904473,
 'Xe': 131.9041535,
 'Cs': 132.9054519,
 'Ba': 137.9052472,
 'La': 138.9063533,
 'Ce': 139.9054387,
 'Pr': 140.9076528,
 'Nd': 141.9077233,
 'Sm': 151.9197324,
 'Eu': 152.9212303,
 'Gd': 157.9241039,
 'Tb': 158.9253468,
 'Dy': 163.9291748,
 'Ho': 164.9303221,
 'Er': 165.9302931,
 'Tm': 168.9342133,
 'Yb': 173.9388621,
 'Lu': 174.9407718,
 'Hf': 179.94655,
 'Ta': 180.9479958,
 'W': 183.9509312,
 'Re': 186.9557531,
 'Os': 191.9614807,
 'Ir': 192.9629264,
 'Pt': 194.9647911,
 'Au': 196.9665687,
 'Hg': 201.970643,
 'Tl': 204.9744275,
 'Pb': 207.9766521,
 'Bi': 208.9803987,
 'Th': 232.0380553,
 'Pa': 231.035884,
 'U': 238.0507882}
ELECTRON_MASS_DA=0.000548579909065


def monoisotopic_mass(counts):
    if not counts or any(k not in MONOISOTOPIC_MASS for k in counts): return None
    return math.fsum(MONOISOTOPIC_MASS[k]*v for k,v in counts.items())


def explicit_observed_mz(node,spectrum_type):
    """Only an author's explicit peak annotation, never a trace or axis estimate."""
    if spectrum_type!='MS' or not isinstance(node,dict): return None
    if not node.get('peak_id'): return None
    value=node.get('observed_x_value'); unit=compact(node.get('observed_x_unit') or '').casefold()
    if type(value) not in (int,float) or not math.isfinite(value) or value<=0: return None
    if unit not in ('m/z','mass(m/z)','mass/charge','mass-to-charge','th','thomson','m/z(th)'): return None
    return float(value)


def sulfur_mass_diagnostic(formula,discovery,scoped,node,spectrum_type,allow_inferred=False):
    """Evaluate S hypotheses without modifying any accepted chemistry.

    One site is varied at a time. Other ligands must already be computable;
    otherwise no full candidate mass is fabricated. Charge comes only from
    the explicit formula. No adduct/electron/charge guesses are made; the
    formula is assumed to include the reported ionic composition. Theoretical
    m/z refers to its monoisotopic ion, not necessarily an experimental centroid.
    """
    if not formula or discovery['status']!='IDENTIFIED': return None
    observed=explicit_observed_mz(node,spectrum_type)
    sites=[]
    for l in discovery['ligands']:
        ph=l['placeholder']; row=scoped[ph]
        assessment=row.get('sulfur_assessment')
        if l['abbreviation']!='S' or not assessment: continue
        candidates=[]
        for h in assessment['candidate_fragments']:
            fragment=h['fragment_formula']
            # Temporary hypothesis only; not inserted into ligand_rows/final.
            trial=dict(scoped)
            trial[ph]={'status':'CONFIRMED','coordinated_fragment_formula':fragment}
            out=elemental(formula,discovery,trial,allow_inferred)
            mass=monoisotopic_mass(out['element_counts']); charge=out['charge']
            c={**h,'is_selected_fragment':row.get('status') in ('CONFIRMED','LITERAL') and row.get('coordinated_fragment_formula') is not None and parse_neutral(row['coordinated_fragment_formula'])==parse_neutral(fragment),
               'candidate_formula':out['elemental_formula'],'neutral_monoisotopic_mass_da':mass,
               'charge':charge,'theoretical_mz':None,'delta_mz_observed_minus_theory':None,
               'delta_ppm':None,'comparison_status':None,'other_sulfur_assumptions':out.get('sulfur_assessments',[])}
            if out['element_counts'] is None:
                c['comparison_status']='OTHER_COMPONENTS_UNRESOLVED'; c['reason']=out['reason']
            elif mass is None: c['comparison_status']='MASS_TABLE_UNAVAILABLE'
            elif charge is None or charge==0: c['comparison_status']='NO_EXPLICIT_CHARGE'
            else:
                mz=(mass-charge*ELECTRON_MASS_DA)/abs(charge)
                if mz<=0: c['comparison_status']='INVALID_ION_MASS'
                else:
                    c['theoretical_mz']=mz
                    if observed is None: c['comparison_status']='NO_EXPLICIT_OBSERVED_MZ'
                    else:
                        c['delta_mz_observed_minus_theory']=observed-mz
                        c['delta_ppm']=(observed-mz)/mz*1e6
                        c['comparison_status']='DIFFERENCE_ONLY_NOT_IDENTITY_PROOF'
            candidates.append(c)
        sites.append({'placeholder':ph,'ligand_id':row.get('ligand_id'),
                      'sulfur_status':row['sulfur_status'],'candidates':candidates})
    if not sites: return None
    return {'original_formula':formula,'observed_mz':observed,'sites':sites,
            'method':'Most-abundant-isotope exact masses; explicit formula charge only; electron mass correction.',
            'limitations':'One site varied at a time; no unknown adduct/charge search; no isotope-envelope or centroid matching; mass differences are diagnostic only and never change sulfur role or formula.'}


# Name-keyed, conservative composition reference. Never identify a ligand
# solely from its abbreviation. A verified paper definition and coordination
# evidence are both required. Extend this table with independently checked
# neutral molecular formulas only.
KNOWN_THIOL_FORMULAS = {name: f for name, f in THIOL_REFERENCE.items()
                       if parse_neutral(f).get('S') == 1}


def _spaced_literal(value):
    return r'\s*'.join(re.escape(c) for c in compact(value))


def explicit_thiolate_resolution(entity):
    """Resolve an explicitly named H-ligand with supported thiolate context.

    This is not a lookup by SG/Capt abbreviation. Require an exact paper
    definition H-<abbr> = <name>, a cluster formula involving the abbreviation,
    and a relevant thiolate statement. If the evidence is insufficient or
    conflicting, return None and leave it to the existing LLM workflow.
    """
    abbr = entity['abbreviation']
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9]*', abbr):
        return None
    # Only explicit H-abbreviation equations. The separator is mandatory.
    h_alias = r'(?<![A-Za-z0-9])H\s*-\s*' + _spaced_literal(abbr) + r'(?![A-Za-z0-9])'
    definition = re.compile(h_alias + r'\s*=\s*([^,;()\n.]+)')
    name_patterns = {name: re.compile(r'^' + _spaced_literal(name) + r'(?![A-Za-z])', re.I)
                     for name in KNOWN_THIOL_FORMULAS}
    found_names = set()
    unknown_definition = False
    candidates = []
    # Prefer an explicit statement about this ligand; also recognize the
    # general SR definition when the same passage links the named H-ligand
    # to a reported M(SG)n-style cluster. No arbitrary thiolate mention.
    general_sr = re.compile(r'(?<![A-Za-z0-9])S\s*R\s+(?:represents?|denotes?|stands\s+for)\s+(?:a\s+)?thiolate\b', re.I)
    specific = re.compile(r'(?<![A-Za-z0-9])' + _spaced_literal(abbr) +
                          r'(?![A-Za-z0-9])\s+(?:is\s+(?:a\s+)?|represents?\s+|denotes?\s+)thiolate\b', re.I)
    formula_patterns = [re.compile(_spaced_literal(f)) for f in entity['formulas']]
    for match in entity['matches']:
        text = norm(match['text'])
        for d in definition.finditer(text):
            # Match the explicitly supplied chemical name, not an inferred synonym.
            name = next((n for n, pat in name_patterns.items() if pat.fullmatch(d.group(1).strip())), None)
            if name is None:
                unknown_definition = True
                continue
            found_names.add(name)
            # Reject nearby explicit qualifications indicating different chemistry.
            if re.search(r'\b(?:disulfide|oxidized glutathione|disulphide|doubly deprotonated)\b', text, re.I):
                continue
            coordination = specific.search(text) or general_sr.search(text)
            if not coordination or not any(p.search(text) for p in formula_patterns):
                continue
            # Keep one contiguous source excerpt joining definition, cluster
            # formula and coordination evidence. All quotes are validated below.
            formula_hit = next(p.search(text) for p in formula_patterns if p.search(text))
            lo = min(d.start(), coordination.start(), formula_hit.start())
            hi = max(d.end(), coordination.end(), formula_hit.end())
            # Avoid stitching unrelated paragraphs or distant source regions.
            if hi - lo > 1200:
                continue
            quote = text[lo:hi]
            if quote_in(match['text'], quote):
                candidates.append((name, {'page':match['page'], 'text':quote}))
    if unknown_definition or len(found_names) != 1 or not candidates:
        return None
    name, evidence = candidates[0]
    free = KNOWN_THIOL_FORMULAS[name]
    counts = parse_neutral(free)
    if counts.get('H', 0) < 1:
        return None
    counts['H'] -= 1
    if not counts['H']:
        del counts['H']
    result = {'ligand_id':entity['ligand_id'], 'status':'CONFIRMED',
              'full_name':name, 'free_ligand_formula':free,
              'coordinated_fragment_formula':hill(counts),
              'ligand_type':'X-type', 'denticity':None, 'evidence':[evidence]}
    validate_schema({'resolutions':[result]}, LIGAND_SCHEMA)
    ligand_check(result, entity)
    return result


# One extra pass only for incomplete ligand results. No speculative synonym table.
LIGAND_RETRY_PROMPT = LIGAND_PROMPT + r'''
SECOND-PASS REVIEW: Re-examine the expanded source evidence for this unresolved
ligand. Look for overlooked definitions, the actual composition in the target
product, synthesis, and explicit or uniquely implied chemical state. Select only
current match IDs; a previous round's numbers may refer to different excerpts.
If the fragment remains uncertain, preserve supported identity and return
UNRESOLVED. Do not force confirmation or reproduce quotations.
'''


def resolve_ligands_with_retry(root, groups, streams, llm, overwrite=False, allow_inferred=False):
    rows = list(groups.values())
    first = {}
    rule_ids = set(); final_cache_ids=set(); final_cache_paths={}
    pending = []
    source_key=digest(streams) if rows else None
    for entity in rows:
        lid=entity['ligand_id']
        key=digest(VERSION,'ordinary-final-v2',LIGAND_PROMPT,LIGAND_RETRY_PROMPT,
                   LIGAND_ID_SCHEMA,llm.signature,source_key,entity)
        path=root/'_cache_ligand_final'/f'{key}.json'
        final_cache_paths[lid]=(path,key)
        def validate_final(r):
            validate_schema({'resolutions':[r]},LIGAND_SCHEMA)
            require(r['ligand_id']==lid and r['status']=='CONFIRMED','invalid final ligand cache')
            ligand_check(r,{'matches':streams})
        prior=None if overwrite else cached(path,key,validate_final)
        if prior is not None:
            first[lid]=prior; final_cache_ids.add(lid); continue
        # If there are distinct named sample scopes, leave the identity/state
        # decision to the model instead of a narrow deterministic rule.
        sample_sets={tuple(sc['sample_labels']) for sc in entity.get('occurrence_scopes',[]) if sc['sample_labels']}
        rule = explicit_thiolate_resolution(entity) if len(sample_sets)<=1 else None
        if rule is not None:
            first[entity['ligand_id']] = rule
            rule_ids.add(entity['ligand_id'])
            print(f"[STEP 8][RULE] {entity['abbreviation']} | explicit name + thiolate evidence | CONFIRMED", flush=True)
        else:
            pending.append(entity)
    first.update(resolve_batches(root, 'ligands', pending, 'ligand_id', LIGAND_PROMPT,
                                 LIGAND_SCHEMA, ligand_check, llm, overwrite))
    retry_rows = []
    retry_by_id = {}
    second = {}
    retry_rule_ids = set()
    for entity in rows:
        lid = entity['ligand_id']
        result = first[lid]
        if result['status'] == 'CONFIRMED' or (allow_inferred and result['status'] == 'INFERRED'):
            continue
        # Broader context around the same literal abbreviation. Do not infer
        # alternate chemical identities or search the internet.
        wider = retrieve(streams, entity['abbreviation'], 'ligand', context=1000, limit=24)
        if re.search(r'(?i)thiol|mercapto|glutathione|captopril|sulfhydryl',
                     ' '.join(m['text'] for m in entity['matches'])) or entity['abbreviation'] in ('SG','PET','BDT','Capt'):
            synthesis = retrieve_thiol_context(streams, entity['abbreviation'], entity['formulas'][0],
                                               context=800, limit=12)
            wider = synthesis + wider
        matches = list(entity['matches'])
        for match in wider:
            if match not in matches:
                matches.append(match)
        if not matches:
            continue  # no new paper evidence available for a second pass
        # Bound the second-pass input. Preserve all original top-ranked hits.
        expanded = {**entity, 'matches': matches[:24]}
        retry_by_id[lid] = expanded
        sample_sets={tuple(sc['sample_labels']) for sc in entity.get('occurrence_scopes',[]) if sc['sample_labels']}
        rule = explicit_thiolate_resolution(expanded) if len(sample_sets)<=1 else None
        if rule is not None:
            second[lid] = rule
            retry_rule_ids.add(lid)
            print(f"[STEP 8][RULE-RETRY] {entity['abbreviation']} | CONFIRMED", flush=True)
        else:
            retry_rows.append(expanded)
    write_json(root/'ligand_evidence_retry.json', {'ligands': list(retry_by_id.values())})
    second.update(resolve_batches(root, 'ligands_retry', retry_rows, 'ligand_id',
                                 LIGAND_RETRY_PROMPT, LIGAND_SCHEMA, ligand_check,
                                 llm, overwrite))
    final = dict(first)
    diagnostics = []
    rank = {'UNRESOLVED': 0, 'INFERRED': 1, 'CONFIRMED': 2}
    for entity in rows:
        lid = entity['ligand_id']
        initial = first[lid]
        later = second.get(lid)
        # Never replace a stronger result with a weaker one. If two incomplete
        # results have equal rank, prefer more verified evidence, then populated
        # fields, without merging potentially incompatible chemical identities.
        def quality(result):
            return (rank[result['status']], bool(result['evidence']),
                    sum(result[k] is not None for k in ('full_name', 'free_ligand_formula',
                                                        'coordinated_fragment_formula')))
        if later is not None and quality(later) > quality(initial):
            final[lid] = later
        diagnostics.append({
            'ligand_id': lid, 'abbreviation': entity['abbreviation'],
            'resolution_method': 'CONFIRMED_FINAL_CACHE' if lid in final_cache_ids else 'EXPLICIT_NAME_THIOLATE_RULE' if lid in rule_ids or lid in retry_rule_ids else 'LLM',
            'initial_match_count': len(entity['matches']),
            'retry_match_count': len(retry_by_id.get(lid, {}).get('matches', [])),
            'initial_result': initial, 'retry_result': later, 'final_result': final[lid],
            'retrieval_status': 'MATCHES_FOUND' if entity['matches'] or retry_by_id.get(lid) else 'NO_MATCHES',
            'final_evidence_count': len(final[lid]['evidence']),
        })
        if final[lid]['status']=='CONFIRMED' and lid not in final_cache_ids:
            path,key=final_cache_paths[lid]; save_cache(path,key,final[lid])
        print(f"[STEP 8][LIGAND] {entity['abbreviation']} | matches={len(entity['matches'])} | "
              f"first={initial['status']} | retry={later['status'] if later else 'NOT_RUN'} | "
              f"final={final[lid]['status']}", flush=True)
    write_json(root/'ligand_resolution_diagnostics.json', {'ligands': diagnostics})
    return final


def restore_fulltext(spectra_root, evidence, streams, llm, overwrite=False, allow_inferred=False, **options):
    root=Path(spectra_root)
    # Old local caches may have misclassified R in SR as a chemical alias.
    # Preserve the observed composition expression and defer it to the scoped
    # sulfur resolver; never try to restore R as an entire compound formula.
    inputs=[]; retained={}
    for row,folder in iter_spectra(root):
        old=read_json(folder/LOCAL); inputs.append((row,folder,old))
        caption=read_text(folder/'caption.txt'); related=read_text(folder/'related_text.txt')
        for oid,node in object_nodes(old):
            l=node['chemical_information']['local_formula_resolution']
            rescue=retain_generic_alias_formula(l,image_evidence_quotes(node),caption,related)
            if rescue is not None:
                retained[(row['spectrum_id'],oid)]=rescue
    groups=[]
    for g in evidence['aliases']:
        remaining=[o for o in g['occurrences'] if (o['spectrum_id'],o['object_id']) not in retained]
        if remaining: groups.append({**g,'occurrences':remaining})
    alias_results=resolve_batches(root,'aliases',groups,'entity_id',ALIAS_PROMPT,ALIAS_SCHEMA,alias_check,llm,overwrite)
    alias_occ={}
    for g in groups:
        for o in g['occurrences']: alias_occ[(o['spectrum_id'],o['object_id'],o['placeholder'])]=alias_results[g['entity_id']]
    write_json(root/'thiol_deferred_aliases.json',{'retained':[{'spectrum_id':sid,'object_id':oid,'formula':v[0],'status':v[1]} for (sid,oid),v in retained.items()]})
    formula_records={}; spectra=[]
    for row,folder,old in inputs:
        data=deepcopy(old)
        for oid,node in object_nodes(data):
            chem=node['chemical_information']; l=chem['local_formula_resolution']; f=l['molecular_formula']; resolved=[]
            rescue=retained.get((row['spectrum_id'],oid))
            if rescue is not None:
                f=rescue[0]
            elif l['formula_status']=='NEEDS_FULLTEXT':
                template=l['formula_template']; complete=True
                for a in l['unresolved_aliases']:
                    r=alias_occ[(row['spectrum_id'],oid,a['placeholder'])]; resolved.append({'alias':a,**r})
                    if r['status']!='CONFIRMED': complete=False
                    else: template=substitute_confirmed_alias(template,a,r['replacement'])
                f=template if complete else None
            status=rescue[1] if rescue is not None else (('RESTORED_FULLTEXT' if f else 'UNRESOLVED') if l['formula_status']=='NEEDS_FULLTEXT' else l['formula_status'])
            chem['formula_restoration']={'molecular_formula':f,'status':status,'alias_resolutions':resolved}
            if f and f not in formula_records: formula_records[f]={'formula_id':f'formula_{len(formula_records)+1}','formula':f}
        validate_preserved(old,data); write_json(folder/ALIAS_STAGE,data); spectra.append((row,folder,data))
    # Discover all abbreviations only AFTER restoring aliases, using one formula-level pass.
    discoveries=resolve_batches(root,'ligand_discovery',list(formula_records.values()),'formula_id',DISCOVERY_PROMPT,DISCOVERY_SCHEMA,discovery_check,llm,overwrite)
    # Discovery is only syntax-level. Identical formulas may refer to different
    # samples; their generic symbols must be resolved by occurrence, not formula.
    for f,e in formula_records.items():
        fid=e['formula_id']
        discoveries[fid]=complete_discovery(f,discoveries[fid],split_formula_charge,
                                             parse_neutral,discovery_check)
    occurrence_rows=[]
    for row,folder,data in spectra:
        nodes=dict(object_nodes(data))
        caption=read_text(folder/'caption.txt')
        related=read_text(folder/'related_text.txt')
        for oid,node in nodes.items():
            chem=node['chemical_information']; f=chem['formula_restoration']['molecular_formula']
            if not f: continue
            d=discoveries[formula_records[f]['formula_id']]
            labels=image_evidence_quotes(node)
            # Peak context also contains its own parent trace label, never other traces.
            parent=nodes.get(oid.rsplit('/',1)[0]) if '/' in oid else None
            if parent and parent.get('trace_label') and parent['trace_label'] not in labels:
                labels.append(parent['trace_label'])
            # Sample association gets the local evidence, not just a generic formula.
            occurrence={'spectrum_id':row['spectrum_id'],'object_id':oid,'labels':labels,
                        'caption':caption[:4000],'related_text':related[:5000],
                        'local_evidence':chem['local_formula_resolution']['evidence'],
                        'observed_mz':explicit_observed_mz(node,row.get('spectrum_type'))}
            occurrence_rows.append((f,d,occurrence))
    # Detect differing explicit object labels for identical generic formulas.
    contexts={}
    for f,d,o in occurrence_rows:
        if any(is_generic(x['abbreviation']) for x in d['ligands']):
            distinct=tuple(sorted(set(compact(x) for x in sample_anchor_labels(o['labels'],f))))
            if distinct: contexts.setdefault(f,set()).add(distinct)
    ordinary={}; special=[]; bindings={}; n=0; retrieval_memo={}
    for f,d,o in occurrence_rows:
        for l in d['ligands']:
            abbr=l['abbreviation']; ph=l['placeholder']
            binding_key=(o['spectrum_id'],o['object_id'],ph)
            if is_generic(abbr):
                n+=1
                retrieval_key=(abbr,f,tuple(sample_anchor_labels(o['labels'],f)))
                if retrieval_key not in retrieval_memo:
                    retrieval_memo[retrieval_key]=build_entity(streams,abbr,f,o)
                entity={'ligand_id':f'ligand_{n}','abbreviation':abbr,'formulas':[f],
                        'occurrences':[{**o,'placeholder':ph}],
                        'shared_formula_ambiguous':len(contexts.get(f,set()))>1,
                        'matches':retrieval_memo[retrieval_key]}
                special.append(entity); bindings[binding_key]=entity['ligand_id']
            else:
                if abbr not in ordinary:
                    n+=1
                    ordinary[abbr]={'ligand_id':f'ligand_{n}','abbreviation':abbr,
                                    'formulas':[],'occurrence_scopes':[],'matches':retrieve(streams,abbr,'ligand')}
                entity=ordinary[abbr]
                if f not in entity['formulas']: entity['formulas'].append(f)
                scope={'formula':f,'sample_labels':sample_anchor_labels(o['labels'],f)}
                if scope not in entity['occurrence_scopes']: entity['occurrence_scopes'].append(scope)
                bindings[binding_key]=entity['ligand_id']
    write_json(root/'ligand_evidence.json',{'ligands':list(ordinary.values())+special})
    normal_results=resolve_ligands_with_retry(root,ordinary,streams,llm,overwrite,allow_inferred)
    special_results=resolve_special(root,special,streams,llm,parse_neutral,hill,overwrite)
    results={**normal_results,**special_results}
    # A confirmed shared group has already passed independent checks for every
    # member. Map the original occurrence IDs to one article-level identity.
    # S retains individual role/assessment rows (not counted as organic ligands
    # when atomic); these can still share a single model decision.
    canonical={lid:lid for lid in results}
    for e in special:
        lid=e['ligand_id']; r=results[lid]
        if e['abbreviation']!='S' and r['status']=='CONFIRMED':
            canonical[lid]=r.get('shared_resolution_id',lid)
    bindings={k:canonical[v] for k,v in bindings.items()}
    unique_special=[e for e in special if canonical[e['ligand_id']]==e['ligand_id']]
    ordinary_ids={e['ligand_id'] for e in ordinary.values()}
    write_json(root/'ligand_deduplication.json',{
        'ordinary_unique':len(ordinary),'ordinary_occurrences':sum(v in ordinary_ids for v in bindings.values()),
        'unique_formula_count':len(formula_records),'special_occurrences':len(special),
        'special_unique_rows':len(unique_special),
        'canonical_ligand_ids':canonical,
        'scope_policy':'Only independently validated confirmed generic groups are merged; S retains per-site assessments.'})
    # Global list may have repeated abbreviation SR, with unique ligand_id and
    # occurrence scopes. Preserve the original public ligand schema in each row.
    # Maintain the legacy placeholder/ligand_id index for downstream cards.
    # The is_ligand field distinguishes actual ligand records from S atom
    # sites (False) and ambiguous sites (None); do not count the latter as ligands.
    by_id={e['ligand_id']:{'abbreviation':e['abbreviation'],'is_ligand':True,
                          'entity_role':'LIGAND',**results[e['ligand_id']]}
           for e in list(ordinary.values())+unique_special}
    sulfur_mass_audit=[]
    for row,folder,old in spectra:
        data=deepcopy(old)
        for oid,node in object_nodes(data):
            c=node['chemical_information']; f=c['formula_restoration']['molecular_formula']
            d=discoveries[formula_records[f]['formula_id']] if f else {'status':'UNRESOLVED','template':None,'ligands':[]}
            ids=[bindings[(row['spectrum_id'],oid,x['placeholder'])] for x in d['ligands']]
            c['ligand_restoration']={'discovery':d,'ligands':[by_id[x] for x in dict.fromkeys(ids)]}
        validate_preserved(old,data); write_json(folder/LIGAND_STAGE,data)
        final=deepcopy(data)
        for oid,node in object_nodes(final):
            c=node['chemical_information']; f=c['formula_restoration']['molecular_formula']
            d=c['ligand_restoration']['discovery']
            scoped={x['placeholder']:by_id[bindings[(row['spectrum_id'],oid,x['placeholder'])]]
                    for x in d['ligands']}
            c['elemental_composition']=elemental(f,d,scoped,allow_inferred)
            mass_audit=sulfur_mass_diagnostic(f,d,scoped,node,row.get('spectrum_type'),allow_inferred)
            if mass_audit is not None:
                c['elemental_composition']['sulfur_mass_diagnostic']=mass_audit
                sulfur_mass_audit.append({'spectrum_id':row['spectrum_id'],'object_id':oid,**mass_audit})
            if not f and c['formula_restoration']['status']!='NOT_APPLICABLE': c['elemental_composition']['status']='UNRESOLVED'
        validate_preserved(data,final); write_json(folder/FINAL,final)
    write_json(root/'sulfur_mass_diagnostics.json',{'objects':sulfur_mass_audit})
    write_json(root/'chemical_resolution.json',{'aliases':list(alias_results.values()),
               'formula_discovery':list(discoveries.values()),'ligands':list(by_id.values())})
    # Separate binding sidecar documents which SR/S position belongs to each sample.
    write_json(root/'ligand_scope_bindings.json',{'bindings':[
        {'spectrum_id':sid,'object_id':oid,'placeholder':ph,'ligand_id':lid}
        for (sid,oid,ph),lid in bindings.items()]})
    print('[STEP 8]',len(spectra),'spectra;',len(by_id),'ligand identities;',len(special),'scoped sulfur candidates ->',len(unique_special),'unique/site rows')
    return len(spectra)

# === Step 9: MS-specific chemical fields ===
def ligand_html(ligand):
    from Step_9_Spectrum_card_generation import h, status, fields, evidence_rows
    return ('<div class="ligand"><b>' + h(ligand.get('abbreviation')) + '</b> · ' + status(ligand.get('status'))
            + fields([('Name', ligand.get('full_name')), ('Free ligand', ligand.get('free_ligand_formula')),
                      ('Coordinated fragment', ligand.get('coordinated_fragment_formula')),
                      ('Ligand type', ligand.get('ligand_type')), ('Denticity', ligand.get('denticity'))])
            + evidence_rows(ligand.get('evidence'), 'Ligand evidence') + '</div>')


def chemical_html(node):
    from Step_9_Spectrum_card_generation import h, status, fields, labels, evidence_rows
    c = node.get('chemical_information')
    if not c:
        return '<div class="note">Chemical information unavailable</div>'
    local = c.get('local_formula_resolution', {})
    restored = c.get('formula_restoration', {})
    lr = c.get('ligand_restoration', {})
    el = c.get('elemental_composition', {})
    f = restored.get('molecular_formula')
    st = restored.get('status')
    if st == 'NOT_APPLICABLE' and not f:
        return '<div class="note">Formula: not applicable</div>'
    result = '<div class="chemical">' + status(st)
    if f:
        result += f'<div class="formula">{h(f)}</div>'
    else:
        result += '<div class="note">Molecular formula not resolved</div>'
    result += fields([('Elemental formula', el.get('elemental_formula')), ('Charged formula', el.get('charged_formula')),
                      ('Charge', el.get('charge')), ('Composition status', el.get('status')),
                      ('Reason', el.get('reason'))])
    ligs = lr.get('ligands', [])
    if ligs:
        result += '<details open><summary>Ligands (' + str(len(ligs)) + ')</summary>' + ''.join(ligand_html(x) for x in ligs) + '</details>'
    details = fields([('Local status', local.get('formula_status')), ('Local formula', local.get('molecular_formula')),
                      ('Formula template', local.get('formula_template')),
                      ('Unresolved aliases', labels([x['term'] for x in local.get('unresolved_aliases', [])])),
                      ('Expanded formula', el.get('expanded_formula')),
                      ('Element counts', json.dumps(el['element_counts'], ensure_ascii=False) if el.get('element_counts') else None),
                      ('Ligand discovery', lr.get('discovery', {}).get('status'))])
    details += evidence_rows(local.get('evidence'), 'Local formula evidence')
    for a in restored.get('alias_resolutions', []):
        details += '<div class="ligand">' + fields([('Alias', a.get('alias', {}).get('term')), ('Replacement', a.get('replacement')), ('Status', a.get('status'))]) + evidence_rows(a.get('evidence'), 'Full-text alias evidence') + '</div>'
    if details:
        result += '<details><summary>Restoration details &amp; evidence</summary>' + details + '</details>'
    return result + '</div>'
