"""Shared contracts, strict JSON validation and MetaChat API client."""
from __future__ import annotations
import base64, hashlib, json, os, re, time, unicodedata
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from specextra_config import PROJECT_ROOT
from jsonschema import Draft202012Validator

TYPES = ('MS','UV_VIS','TRANSIENT_ABSORPTION','NMR','PL','XPS','CD','PXRD','IR','LIFETIME_DECAY','EPR','AES','RAMAN')
VERSION = '13types-1.0'
ROOT_NAME = 'Spectra'
MANIFEST = '_SPECTRUM_SUMMARY.json'
VISUAL = 'spectrum_visual_information.json'
LOCAL = 'local_formula_resolution.json'
FINAL = 'restored_chemical_information.json'

# Credentials are configured in the main script or supplied explicitly.
API_KEY = os.getenv('METACHAT_API_KEY', '')
BASE_URL = os.getenv('METACHAT_BASE_URL', 'https://llm-api.mmchat.xyz/v1')
MODEL = os.getenv('SPECEXTRA_ANALYSIS_MODEL', 'gpt-4o')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _replace_json_with_retry(tmp, path, timeout=8.0):
    """Publish a complete JSON file, retrying transient Windows sharing errors."""
    deadline = time.monotonic() + timeout
    delay = 0.05
    while True:
        try:
            os.replace(tmp, path)
            return
        except OSError as exc:
            # On Windows, a reader, indexer or security scanner may temporarily
            # deny replacement of an otherwise writable file.
            retryable = (
                getattr(exc, 'winerror', None) in (5, 32, 33)
                or (os.name == 'nt' and isinstance(exc, PermissionError))
            )
            remaining = deadline - time.monotonic()
            if not retryable or remaining <= 0:
                if retryable and hasattr(exc, 'add_note'):
                    exc.add_note(
                        f'JSON replacement still blocked after {timeout:g} s: {path}. '
                        'Close other SpecExtra instances and check file/folder access.'
                    )
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 0.5)


def write_json(path, obj):
    """Atomically write strict UTF-8 JSON, preserving the last valid file on error."""
    import tempfile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Serialize before touching disk; never replace valid JSON with invalid data.
    payload = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    tmp = None
    try:
        # Every writer gets its own short filename in the destination directory.
        # This avoids shared .tmp collisions and keeps Windows paths short.
        # Close the file before os.replace; Windows may reject open temp files.
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', dir=path.parent,
            prefix='.j', suffix='.tmp', delete=False
        ) as stream:
            tmp = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        _replace_json_with_retry(tmp, path)
    finally:
        # Never unlink the destination. If replacement fails, preserve the
        # previous valid marker and remove only this invocation's temp file.
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                # Cleanup failure must not mask the original exception.
                pass


def read_text(path):
    p = Path(path)
    return p.read_text(encoding='utf-8-sig', errors='replace') if p.is_file() else ''


def digest(*values):
    h = hashlib.sha256()
    for value in values:
        data = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
        h.update(len(data).to_bytes(8, 'big')); h.update(data)
    return h.hexdigest()


def norm(s):
    return unicodedata.normalize('NFKC', str(s)).translate(str.maketrans('−–—','---'))


def compact(s):
    return re.sub(r'\s+', '', norm(s))


def quote_in(text, quote):
    return isinstance(quote, str) and bool(quote.strip()) and ' '.join(norm(quote).split()) in ' '.join(norm(text).split())


def iter_spectra(root):
    root = Path(root)
    for row in read_json(root / MANIFEST)['spectra']:
        folder = root / row['spectrum_type'] / row['spectrum_id']
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        yield row, folder

# JSON Schema: every declared property is required, no additional properties.
def obj(**props):
    return {'type':'object','properties':props,'required':list(props),'additionalProperties':False}

def arr(item): return {'type':'array','items':item}
def enum(*items): return {'enum':list(items)}
S = {'type':'string','minLength':1,'pattern':r'\S'}
NS = {'anyOf':[S,{'type':'null'}]}
N = {'type':['number','null']}
COUNT = {'type':'integer','minimum':0}
PEAK = obj(peak_id=S,raw_label=S,observed_x_value=N,observed_x_unit=NS,observed_formula=NS,evidence=obj(image=NS))
TRACE = obj(trace_id=S,trace_label=NS,color=NS,line_style=enum('solid','dashed','dotted','dash_dot','stick','scatter','mixed','unknown'),trace_role=enum('experimental','simulated','calculated','fitted','reference','background','component','residual','unknown'),relative_position=NS,peak_count=COUNT,peaks=arr(PEAK))
ASSOC = obj(association_type=enum('labelled_peak','trace','region'),main_label=NS,linked_main_trace_id=NS,linked_main_peak_id=NS,evidence=S)
INSET = obj(inset_id=S,inset_type=enum('zoomed_spectrum','isotope_envelope','auxiliary_spectrum','other','unknown'),visible_labels=arr(S),label_association=obj(status=enum('linked','unlinked','unknown'),targets=arr(ASSOC)),trace_count=COUNT,traces=arr(TRACE),unassigned_peak_labels=arr(S))
VISUAL_SCHEMA = obj(spectrum_type=enum(*TYPES),panel_label=NS,panel_type=enum('full_spectrum','zoomed_spectrum','isotope_envelope','other','unknown'),visible_identity_labels=arr(S),main_spectrum=obj(trace_count=COUNT,traces=arr(TRACE),unassigned_peak_labels=arr(S)),Inset=obj(inset_count=COUNT,insets=arr(INSET)))


def validate_schema(data, schema):
    Draft202012Validator(schema).validate(data)


def require(test, message):
    if not test: raise ValueError(message)


def validate_visual(data, spectrum_type):
    validate_schema(data, VISUAL_SCHEMA)
    require(data['spectrum_type']==spectrum_type, 'spectrum_type mismatch')
    def check_traces(block, prefix):
        require(block['trace_count']==len(block['traces']), 'trace_count mismatch')
        for i,t in enumerate(block['traces'],1):
            require(t['trace_id']==f'{prefix}{i}', 'invalid trace ID/order')
            require(t['peak_count']==len(t['peaks']), 'peak_count mismatch')
            for j,p in enumerate(t['peaks'],1):
                require(p['peak_id']==f'peak_{j}', 'invalid peak ID/order')
                require(p['observed_x_value'] is not None or p['observed_x_unit'] is None, 'unit without value')
                if p['observed_formula'] is not None:
                    require(bool(re.search(r'[A-Z]', p['observed_formula'])) and not re.search(r'[,=:;]', p['observed_formula']),
                            'observed_formula must be a printed chemical expression, not a numeric tuple or parameter label')
    check_traces(data['main_spectrum'],'trace_')
    main={t['trace_id']:t for t in data['main_spectrum']['traces']}
    ins=data['Inset']; require(ins['inset_count']==len(ins['insets']),'inset_count mismatch')
    for i,z in enumerate(ins['insets'],1):
        require(z['inset_id']==f'inset_{i}', 'invalid inset ID/order')
        check_traces(z,'inset_trace_')
        a=z['label_association']; require(bool(a['targets'])==(a['status']=='linked'),'invalid association status')
        for target in a['targets']:
            t,p=target['linked_main_trace_id'],target['linked_main_peak_id']
            k=target['association_type']
            require(t is None or t in main,'invalid main trace reference')
            if k=='labelled_peak':
                require(t in main and p is not None,'peak association missing trace or peak')
                pp={v['peak_id']:v for v in main[t]['peaks']}
                require(p in pp and target['main_label']==pp[p]['raw_label'],'invalid peak reference/label')
            else:
                require(p is None,'non-peak association must not reference peak')
                if k=='trace': require(t in main and target['main_label']==main[t]['trace_label'],'invalid trace association')
    return data


def normalize_visual_ids(data, spectrum_type, association_audit=None, count_audit=None,
                         id_audit=None):
    """Assign IDs from explicit array positions, even when model IDs repeat.

    Resolve existing links using original ID and exact label constraints only.
    Never guess which of several matching observations is intended. Never
    merge, add, delete or reorder visual observations to repair IDs/counts.
    """
    validate_schema(data, VISUAL_SCHEMA)
    require(data['spectrum_type'] == spectrum_type, 'spectrum_type mismatch')
    out = deepcopy(data)
    changes = []

    def normalize_count(block, count_field, array_field, path):
        old, new = block[count_field], len(block[array_field])
        if old != new:
            if count_audit is not None:
                count_audit.append({'path': path, 'field': count_field,
                                    'array_field': array_field, 'reported': old,
                                    'actual': new,
                                    'reason': 'derived_from_explicit_array'})
            block[count_field] = new

    def assign_ids(items, field, prefix, path):
        counts = {}
        for item in items:
            counts[item[field]] = counts.get(item[field], 0) + 1
        for i, item in enumerate(items, 1):
            old, new = item[field], f'{prefix}{i}'
            duplicate = counts[old] > 1
            if duplicate or old != new:
                reason = 'duplicate_original_id' if duplicate else 'canonical_array_order'
                changes.append(f'{path}[{i}] {field}: {old} -> {new} ({reason})')
                if id_audit is not None:
                    id_audit.append({'path': path, 'position': i, 'field': field,
                                     'original_id': old, 'normalized_id': new,
                                     'reason': reason})
            item[field] = new

    def normalize_traces(block, prefix, path):
        normalize_count(block, 'trace_count', 'traces', path)
        assign_ids(block['traces'], 'trace_id', prefix, path)
        for trace in block['traces']:
            tp = f'{path}/{trace["trace_id"]}'
            normalize_count(trace, 'peak_count', 'peaks', tp)
            assign_ids(trace['peaks'], 'peak_id', 'peak_', tp)

    # Parallel arrays, not dicts keyed by potentially duplicated model IDs.
    old_main = data['main_spectrum']['traces']
    normalize_traces(out['main_spectrum'], 'trace_', 'main')
    new_main = out['main_spectrum']['traces']
    ins = out['Inset']
    normalize_count(ins, 'inset_count', 'insets', 'Inset')
    assign_ids(ins['insets'], 'inset_id', 'inset_', 'Inset')
    for zi, z in enumerate(ins['insets']):
        old_z = data['Inset']['insets'][zi]['inset_id']
        normalize_traces(z, 'inset_trace_', z['inset_id'])
        assoc = z['label_association']
        original_assoc = deepcopy(assoc)
        events, valid_targets = [], []

        def note(reason, original, replacement=None):
            events.append({'reason': reason, 'original_target': deepcopy(original),
                           'replacement_target': deepcopy(replacement)})

        if assoc['status'] != 'linked':
            if assoc['targets']:
                note('status_targets_conflict', None)
                assoc.update(status='unknown', targets=[])
        else:
            for a in assoc['targets']:
                original = deepcopy(a)
                t, p = a['linked_main_trace_id'], a['linked_main_peak_id']
                kind, label = a['association_type'], a['main_label']
                candidates = [i for i, tr in enumerate(old_main) if tr['trace_id'] == t] if t is not None else []
                if t is not None and not candidates:
                    note('invalid_main_trace_reference', original)
                    continue
                if kind == 'labelled_peak':
                    if t is None:
                        note('missing_main_trace_reference', original)
                        continue
                    # Match across only traces bearing the supplied old ID.
                    # A supplied peak ID is a hard constraint, not a hint.
                    matches = [(i, j) for i in candidates
                               for j, peak in enumerate(old_main[i]['peaks'])
                               if label is not None and peak['raw_label'] == label
                               and (p is None or peak['peak_id'] == p)]
                    trace_matches = [i for i in candidates if label is not None
                                     and old_main[i]['trace_label'] == label] if p is None else []
                    if len(matches) == 1 and not trace_matches:
                        i, j = matches[0]
                        a['linked_main_trace_id'] = new_main[i]['trace_id']
                        a['linked_main_peak_id'] = new_main[i]['peaks'][j]['peak_id']
                        if p is None:
                            note('missing_peak_id_unique_exact_label', original, a)
                        elif len(candidates) > 1 or sum(v['peak_id'] == p for v in old_main[i]['peaks']) > 1:
                            note('duplicate_id_unique_exact_label', original, a)
                    elif not matches and len(trace_matches) == 1 and p is None:
                        i = trace_matches[0]
                        a.update(association_type='trace', linked_main_trace_id=new_main[i]['trace_id'],
                                 linked_main_peak_id=None)
                        note('missing_peak_id_exact_trace_label', original, a)
                    else:
                        note('ambiguous_or_conflicting_peak_reference', original)
                        continue
                elif kind == 'trace':
                    if p is not None:
                        note('non_peak_association_has_peak_reference', original)
                        continue
                    matching = [i for i in candidates if old_main[i]['trace_label'] == label]
                    if len(matching) != 1 or (len(candidates) > 1 and label is None):
                        note('ambiguous_or_conflicting_trace_reference', original)
                        continue
                    a['linked_main_trace_id'] = new_main[matching[0]]['trace_id']
                    if len(candidates) > 1:
                        note('duplicate_trace_id_unique_exact_label', original, a)
                else:  # region: no structured peak/trace label to disambiguate
                    if p is not None:
                        note('non_peak_association_has_peak_reference', original)
                        continue
                    if t is not None:
                        if len(candidates) != 1:
                            note('ambiguous_region_trace_reference', original)
                            continue
                        a['linked_main_trace_id'] = new_main[candidates[0]]['trace_id']
                valid_targets.append(a)
            assoc['targets'] = valid_targets
            if not valid_targets:
                assoc['status'] = 'unknown'
                if not events:
                    note('linked_without_targets', None)

        if events:
            if association_audit is not None:
                association_audit.append({'inset_id_original': old_z, 'inset_id': z['inset_id'],
                    'original_association': original_assoc,
                    'normalized_association': deepcopy(assoc), 'events': events})
            changes.append(f'{z["inset_id"]}: association repaired/conservatively unresolved; '
                           f'{len(events)} event(s), final status={assoc["status"]}')
    validate_visual(out, spectrum_type)
    return out, changes


def objects(visual):
    """Immutable object paths: distinguish peak_1 in every trace and inset."""
    yield 'panel', 'panel', {'labels':visual['visible_identity_labels']}
    for t in visual['main_spectrum']['traces']:
        k='main/'+t['trace_id']
        yield k,'trace',{'labels':[t['trace_label']] if t['trace_label'] else []}
        for p in t['peaks']:
            yield k+'/'+p['peak_id'],'peak',p
    for z in visual['Inset']['insets']:
        k=z['inset_id']
        yield k,'inset',{'labels':z['visible_labels'],'label_association':z['label_association']}
        for t in z['traces']:
            tk=k+'/'+t['trace_id']
            yield tk,'inset_trace',{'labels':[t['trace_label']] if t['trace_label'] else []}
            for p in t['peaks']:
                yield tk+'/'+p['peak_id'],'inset_peak',p

def image_evidence_quotes(fields):
    """Only decoded, object-local visual observations, never serialized JSON.

    objects() uses 'labels' for panel/trace/inset and raw_label/observed_formula
    for peaks. Do not read IDs, schema keys, visual descriptions or child peaks.
    Explicit, validated inset links may expose the linked label itself.
    """
    out = []
    def add(value):
        if isinstance(value, str) and value.strip() and value not in out:
            out.append(value)
    for key in ('labels', 'raw_label', 'observed_formula', 'trace_label',
                'visible_identity_labels', 'visible_labels'):
        value = fields.get(key)
        for item in value if isinstance(value, list) else [value]:
            add(item)
    association = fields.get('label_association')
    if isinstance(association, dict) and association.get('status') == 'linked':
        for target in association.get('targets', []):
            if target.get('association_type') in ('labelled_peak', 'trace'):
                add(target.get('main_label'))
    return out


def cached(path, key, validator):
    try:
        data=read_json(path)
        if data['cache_key']!=key: return None
        validator(data['data']); return data['data']
    except Exception:
        return None


def save_cache(path,key,data): write_json(path,{'schema_version':VERSION,'cache_key':key,'data':data})

def parse_llm_json(content):
    """Accept a JSON object or one complete Markdown JSON fence, never repair data."""
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                kind, text = part.get('type'), part.get('text')
            else:
                kind, text = getattr(part, 'type', None), getattr(part, 'text', None)
            require(kind in ('text', 'output_text') and isinstance(text, str),
                    'unexpected non-text response content part')
            parts.append(text)
        content = ''.join(parts)
    require(isinstance(content, str), 'response message.content is null or not text')
    text = content.strip().lstrip('\ufeff').strip()
    require(bool(text), 'response message.content is empty')
    fenced = re.fullmatch(r'```(?:json)?[ \t]*\r?\n(.*?)\r?\n?[ \t]*```', text,
                          flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    def reject(x):
        raise ValueError('non-finite JSON number: '+x)
    def no_duplicates(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError('duplicate JSON key: '+k)
            d[k] = v
        return d
    data = json.loads(text, parse_constant=reject, object_pairs_hook=no_duplicates)
    require(isinstance(data, dict), 'response must be one JSON object')
    return data


def ollama_root(base_url):
    """Accept a loopback Ollama origin or its /v1, /api or /api/chat form."""
    p = urlsplit(str(base_url).strip().rstrip('/'))
    require(p.scheme == 'http' and p.hostname in ('localhost', '127.0.0.1', '::1')
            and not p.username and not p.password and not p.query and not p.fragment,
            'Ollama endpoint must be a local HTTP loopback address.')
    require(p.path in ('', '/v1', '/api', '/api/chat'), 'Invalid Ollama base URL path.')
    return f'{p.scheme}://{p.netloc}'


class LLM:
    def __init__(self, api_key=API_KEY, base_url=BASE_URL, model=MODEL, retries=3, timeout=180, max_tokens=16000):
        api_key = str(api_key or '').strip()
        require(bool(api_key) and not api_key.startswith('填写'),
                '请在主函数中设置有效的 MetaChat API_KEY。')
        self._signature = self.make_signature(base_url, model, max_tokens)
        base_url, model = self._signature[1:3]
        require(type(retries) is int and retries >= 1 and timeout > 0, 'Invalid retry/timeout configuration')
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
        self.model = model
        self.base_url = base_url
        self.retries = retries
        self.max_tokens = max_tokens
        self.calls = []
        self.json_mode = True
        self._api_key = api_key

    @staticmethod
    def make_signature(base_url, model, max_tokens):
        url = str(base_url).strip().rstrip('/')
        p = urlsplit(url)
        require(p.scheme == 'https' and p.hostname and not p.username and not p.password
                and not p.query and not p.fragment and not p.path.endswith('/chat/completions'),
                'MetaChat BASE_URL must be an HTTPS API base URL, not a chat/completions URL')
        model = str(model).strip()
        require(bool(model), 'Missing MetaChat model name')
        require(type(max_tokens) is int and max_tokens > 0, 'max_tokens must be a positive integer')
        return ['metachat-openai-v1', url, model, max_tokens]

    @property
    def signature(self):
        return list(self._signature)

    def _safe(self, value, limit=800):
        text = str(value)
        if self._api_key:
            text = text.replace(self._api_key, '[REDACTED]')
        return text[:limit]

    @staticmethod
    def _unsupported_json_mode(exc):
        status = getattr(exc, 'status_code', None)
        text = str(exc).lower()
        return status in (400, 422) and any(x in text for x in
            ('response_format', 'response format', 'json_object', 'json mode'))

    def call(self, system, payload, schema, validator, image=None, *, stop_on_validation_error=False):
        # Generic adapters can recover malformed multi-object responses without
        # repeating the same full batch. Transport errors still use normal retries.
        retry_limit = self.retries
        prompt = json.dumps(payload, ensure_ascii=False)
        user = prompt if image is None else [
            {'type':'text','text':prompt},
            {'type':'image_url','image_url':{'url':'data:image/png;base64,'+
                base64.b64encode(Path(image).read_bytes()).decode()}}]
        last = None
        context = str(image) if image is not None else 'text-only'
        for i in range(retry_limit):
            t = time.monotonic()
            raw = None
            finish = None
            refusal = None
            record = {'seconds':0, 'prompt_tokens':None, 'completion_tokens':None,
                      'attempt':i+1, 'status':'FAILED', 'image':context,
                      'provider':'metachat', 'model':self.model, 'http_requests':0}
            try:
                messages = [
                    {'role':'system','content':system+'\nStrict JSON Schema:\n'+
                        json.dumps(schema,ensure_ascii=False)},
                    {'role':'user','content':user}]
                if last is not None:
                    messages.append({'role':'user','content':'The previous response failed validation. Regenerate the complete JSON without explanations. Error: '+last[:700]})
                kwargs = dict(model=self.model, messages=messages, temperature=0,
                              max_tokens=self.max_tokens)
                if self.json_mode:
                    kwargs['response_format'] = {'type':'json_object'}
                print(f'[LLM][METACHAT] {self.model} | {context} | attempt {i+1}/{retry_limit}', flush=True)
                try:
                    record['http_requests'] += 1
                    rsp = self.client.chat.completions.create(**kwargs)
                except Exception as exc:
                    if self.json_mode and self._unsupported_json_mode(exc):
                        self.json_mode = False
                        kwargs.pop('response_format', None)
                        print('[LLM][Compatibility] Provider rejected JSON mode; retrying without response_format.', flush=True)
                        record['http_requests'] += 1
                        rsp = self.client.chat.completions.create(**kwargs)
                    else:
                        raise
                usage = getattr(rsp, 'usage', None)
                record.update(prompt_tokens=getattr(usage,'prompt_tokens',None),
                              completion_tokens=getattr(usage,'completion_tokens',None))
                choices = getattr(rsp, 'choices', None)
                require(bool(choices), 'API returned no choices')
                choice = choices[0]
                finish = getattr(choice, 'finish_reason', None)
                message = getattr(choice, 'message', None)
                raw = getattr(message, 'content', None)
                refusal = getattr(message, 'refusal', None)
                record['finish_reason'] = finish
                record['content_type'] = type(raw).__name__
                record['content_length'] = len(raw) if isinstance(raw,str) else None
                require(not refusal, 'model refusal: '+self._safe(refusal))
                require(finish not in ('length','content_filter','tool_calls','function_call'),
                        'unexpected finish_reason: '+str(finish))
                data = parse_llm_json(raw)
                validate_schema(data, schema)
                if schema == VISUAL_SCHEMA:
                    association_audit = []
                    count_audit = []
                    id_audit = []
                    original_visual = data  # normalization deep-copies input
                    data, changes = normalize_visual_ids(data, payload['spectrum_type'],
                                                         association_audit, count_audit, id_audit)
                    if id_audit:
                        record['visual_id_audit'] = id_audit
                    if count_audit:
                        record['visual_count_audit'] = count_audit
                        for event in count_audit:
                            print(f'[LLM][VISUAL-COUNT] {event["path"]}: '
                                  f'{event["field"]} {event["reported"]} -> {event["actual"]}; '
                                  'explicit objects preserved; review if labels may be missing.', flush=True)
                    if changes:
                        record['visual_id_normalization'] = changes
                        print(f'[LLM][VISUAL-ID] {len(changes)} normalization event(s); '
                              'trace/peak observations preserved.', flush=True)
                    if association_audit:
                        record['visual_association_audit'] = association_audit
                        for event in association_audit:
                            print(f'[LLM][INSET-LINK] {event["inset_id"]}: '
                                  f'{event["normalized_association"]["status"]}; '
                                  + ', '.join(e['reason'] for e in event['events']), flush=True)
                validator(data)
                if schema == VISUAL_SCHEMA and image is not None:
                    id_path = Path(image).parent / '_visual_id_audit.json'
                    if id_audit or id_path.exists():
                        try:
                            write_json(id_path, {'spectrum_type':payload['spectrum_type'],
                                       'image':str(image), 'model':self.model,
                                       'visual_digest':digest(data), 'repairs':id_audit,
                                       'original_visual_json':original_visual if id_audit else None})
                        except OSError as exc:
                            record['id_audit_write_error'] = self._safe(exc)
                    count_path = Path(image).parent / '_visual_count_audit.json'
                    if count_audit or count_path.exists():
                        try:
                            write_json(count_path, {'spectrum_type':payload['spectrum_type'],
                                       'image':str(image), 'model':self.model,
                                       'visual_digest':digest(data), 'repairs':count_audit,
                                       'original_visual_json':original_visual if count_audit else None})
                        except OSError as exc:
                            record['count_audit_write_error'] = self._safe(exc)
                            print('[LLM][VISUAL-COUNT] Audit sidecar write failed; '
                                  'count changes retained in API call log.', flush=True)
                    audit_path = Path(image).parent / '_visual_association_audit.json'
                    if association_audit or audit_path.exists():
                        try:
                            write_json(audit_path, {'spectrum_type':payload['spectrum_type'],
                                       'image':str(image), 'model':self.model,
                                       'visual_digest':digest(data), 'repairs':association_audit})
                        except OSError as exc:
                            record['association_audit_write_error'] = self._safe(exc)
                            print('[LLM][INSET-LINK] Audit sidecar write failed; '
                                  'details retained in API call log.', flush=True)
                record['status'] = 'OK'
                return data
            except Exception as exc:
                last = self._safe(f'{type(exc).__name__}: {exc}')
                record['error'] = last
                record['response_preview'] = self._safe(repr(raw))
                print(f'[LLM][FAILED {i+1}/{retry_limit}] model={self.model} image={context}', flush=True)
                print(f'  finish_reason={finish!r}, content_type={type(raw).__name__}, '
                      f'content_length={record.get("content_length")}, error={last}', flush=True)
                print('  response_preview='+record['response_preview'], flush=True)
                if stop_on_validation_error and type(exc).__name__ in (
                        'ResolutionValidationError','ValidationError','JSONDecodeError'):
                    print('[LLM][VALIDATION] Returning to adapter for targeted recovery.',flush=True)
                    break
                if i+1 < retry_limit:
                    time.sleep(2*(i+1))
            finally:
                record['seconds'] = round(time.monotonic()-t,3)
                self.calls.append(record)
        raise RuntimeError(f'LLM JSON request failed after {i+1} attempts; '
                           f'model={self.model}; image={context}; last_error={last}. '
                           'See [LLM][FAILED] diagnostics and _PIPELINE_STATE.json.')

# Cumulative data are plain JSON. Cache keys are in separate private checkpoints.
from copy import deepcopy

def object_nodes(data):
    yield 'panel', data
    for t in data['main_spectrum']['traces']:
        k='main/'+t['trace_id']; yield k,t
        for p in t['peaks']: yield k+'/'+p['peak_id'],p
    for z in data['Inset']['insets']:
        k=z['inset_id']; yield k,z
        for t in z['traces']:
            tk=k+'/'+t['trace_id']; yield tk,t
            for p in t['peaks']: yield tk+'/'+p['peak_id'],p

def validate_preserved(old,new):
    """Every old key/value remains unchanged, including nested visual lists."""
    if isinstance(old,dict):
        require(isinstance(new,dict) and old.keys()<=new.keys(),'lost original key')
        for k,v in old.items(): validate_preserved(v,new[k])
    elif isinstance(old,list):
        require(isinstance(new,list) and len(old)==len(new),'changed array length')
        for a,b in zip(old,new): validate_preserved(a,b)
    else: require(type(old)==type(new) and old==new,'changed original value')

def run_cached_call(path,key,llm,prompt,payload,schema,check,overwrite=False,**kw):
    result=None if overwrite else cached(path,key,check)
    if result is None:
        result=llm.call(prompt,payload,schema,check,**kw); save_cache(path,key,result)
    return result


def batched(rows,n=8):
    for i in range(0,len(rows),n): yield rows[i:i+n]


def check_ids(data,rows,key):
    expected=[r[key] for r in rows]
    ids=[r[key] for r in data['resolutions']]
    expected_set=set(expected)
    require(len(expected)==len(expected_set), 'Duplicate requested IDs')
    counts=Counter(ids)
    missing=[x for x in expected if counts[x]==0]
    duplicates=[x for x,n in counts.items() if n>1]
    foreign=[x for x in counts if x not in expected_set]
    require(not (missing or duplicates or foreign),
            f'missing/duplicate/foreign IDs: missing={missing}; duplicate={duplicates}; foreign={foreign}; expected={expected}')


def check_quotes(result,entity):
    for e in result['evidence']:
        require(any(m['page']==e['page'] and quote_in(m['text'],e['text']) for m in entity['matches']),'unsupported full-text evidence')



def recover_quote(quote, matches):
    """Only normalize Unicode/whitespace; never fuzzy-match or invent evidence."""
    text=norm(quote['text']).strip()
    if not text: return None
    exact=[]
    for m in matches:
        if quote_in(m['text'], text):
            exact.append({'page':m['page'],'text':quote['text']})
    # Prefer the supplied page. Repair page only if the source page is unique.
    same=[x for x in exact if x['page']==quote['page']]
    if same: return same[0]
    if exact and len({x['page'] for x in exact})==1: return exact[0]
    if exact: return None
    # PDF extraction sometimes separates formula characters or joins words.
    # Recover the actual substring from the supplied source, not a paraphrase.
    chars=compact(text)
    if len(chars)<4: return None
    pattern=r'\s*'.join(re.escape(c) for c in chars)
    if chars[0].isalnum(): pattern=r'(?<![A-Za-z0-9])'+pattern
    if chars[-1].isalnum(): pattern+=r'(?![A-Za-z0-9])'
    hits=[]
    for m in matches:
        for hit in re.finditer(pattern,norm(m['text'])):
            hits.append({'page':m['page'],'text':hit.group()})
    same=[x for x in hits if x['page']==quote['page']]
    if same: return same[0]
    if hits and len({x['page'] for x in hits})==1: return hits[0]
    return None



def resolve_batches(root,tag,rows,key,prompt,schema,check,llm,overwrite=False,*,normalize=None):
    out={}
    for i,batch in enumerate(batched(rows),1):
        payload={'entities':batch}; cache_key=digest(VERSION,prompt,schema,llm.signature,payload)
        events=[]
        def validator(data):
            validate_schema(data,schema); check_ids(data,batch,key)
            lookup={e[key]:e for e in batch}
            # Validate a copy first; never partially mutate a rejected response.
            candidate=deepcopy(data); pending=[]
            for r in candidate['resolutions']:
                if normalize is not None:
                    event=normalize(r,lookup[r[key]],tag)
                    if event: pending.append({key:r[key],**event})
                check(r,lookup[r[key]])
            validate_schema(candidate,schema)
            data.clear(); data.update(candidate)
            events.extend(pending)
        cache_path=root/f'_cache_{tag}_{i:03d}.json'
        result=run_cached_call(cache_path,cache_key,llm,prompt,payload,schema,validator,overwrite)
        if events:
            audit_path=root/f'_evidence_audit_{tag}_{i:03d}.json'
            write_json(audit_path,{'cache_key':cache_key,'events':events})
            for event in events:
                print(f'[STEP 8][EVIDENCE] {event[key]}: {event["normalized"]["status"]}; '+', '.join(event['reasons']),flush=True)
        out.update({r[key]:r for r in result['resolutions']})
    return out



def shared_match_table(entities):
    """Deduplicate identical page/excerpt pairs in one API request.

    Return canonical excerpts and entity-local -> request-global ID maps.
    Never join different pages, paraphrase, or discard distinct excerpts.
    The original per-entity matches remain available for validation/cache.
    """
    table=[]; lookup={}; maps=[]
    for entity in entities:
        mapping={}
        for match in entity.get('matches',[]):
            page,text=match['page'],match['text']
            key=(page,text)
            if key not in lookup:
                lookup[key]=len(table)+1
                table.append({'match_id':lookup[key],'page':page,'text':text})
            mapping[match['match_id']]=lookup[key]
        maps.append(mapping)
    return table,maps


# Shared local evidence packing: the adapter supplies the interpretation schema.
def _image_quotes(fields):
    # Keep the repair and the validator on exactly the same decoded label set.
    out = image_evidence_quotes(fields)
    if fields.get('observed_x_value') is not None:
        out.append(str(fields['observed_x_value']))
    if isinstance(fields.get('observed_x_unit'), str):
        out.append(fields['observed_x_unit'])
    return list(dict.fromkeys(out))


def _compact_with_offsets(s):
    """忽略空白及 Unicode 排版差异；保留大小写，并保留原始字符位置。"""
    chars, offsets = [], []
    for i, ch in enumerate(s):
        for c in unicodedata.normalize('NFKC', ch):
            if not c.isspace():
                chars.append(c)
                offsets.append(i)
    return ''.join(chars), offsets


def _compact(s):
    return _compact_with_offsets(s)[0]


def _source_quote(source, quote):
    """返回原始输入中的连续原文，不凭空生成新的文字。"""
    if not isinstance(source, str) or not isinstance(quote, str) or not quote.strip():
        return None
    if quote in source:
        return quote
    q = _compact(quote)
    text, offsets = _compact_with_offsets(source)
    if not q:
        return None
    i = text.find(q)
    if i < 0:
        return None
    return source[offsets[i]:offsets[i + len(q) - 1] + 1]


def _repair_image_quote(quote, candidates):
    # 优先保留输入中实际存在的引用；否则从错误描述中找确实出现的完整标签。
    for text in candidates:
        matched = _source_quote(text, quote)
        if matched:
            return matched
    if not isinstance(quote, str):
        return None
    q = _compact(quote)
    contained = [s for s in candidates if len(_compact(s)) >= 2 and _compact(s) in q]
    return max(contained, key=lambda s: len(_compact(s)), default=None)


def _add_evidence(evidence, source, text):
    record = {'source': source, 'text': text}
    if record not in evidence:
        evidence.append(record)


def _text_blocks(text, size=650):
    """Preserve every source character, with short contiguous evidence blocks."""
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Prefer paragraph/sentence/whitespace boundaries; never rewrite text.
            lo = start + size // 2
            matches = list(re.finditer(r'\n\s*\n|(?<=[.!?])\s+|\s+', text[lo:end]))
            if matches:
                end = lo + matches[-1].end()
        block = text[start:end]
        if block.strip():
            yield block
        start = end


def _make_wire_input(visual, targets, caption, related, *, block_chars=650):
    evidence, lookup, rows = [], {}, []
    def add(source, text):
        key = (source, text)
        if key not in lookup:
            lookup[key] = len(evidence) + 1
            evidence.append({'id': lookup[key], 'source': source, 'text': text})
        return lookup[key]
    # Text is sent once. Identical strings within one source share one ID.
    for source, text in (('caption', caption), ('related_text', related)):
        for block in _text_blocks(text, size=block_chars):
            add(source, block)
    nodes = dict(object_nodes(visual))
    for i, target in enumerate(targets, 1):
        path = target['object_id']
        node = nodes[path]
        row = {'id': i, 'path': path, 'kind': target['object_type'],
               'image_refs': [add('image', q) for q in target['evidence_quotes']]}
        for field in ('panel_label', 'panel_type', 'inset_type', 'color', 'line_style',
                      'trace_role', 'relative_position', 'observed_x_value', 'observed_x_unit'):
            if node.get(field) is not None:
                row[field] = node[field]
        # Explicitly distinguish formula from label, without duplicating its text.
        if node.get('observed_formula'):
            row['printed_formula_ref'] = add('image', node['observed_formula'])
        if node.get('raw_label'):
            row['label_ref'] = add('image', node['raw_label'])
        if node.get('label_association'):
            assoc = node['label_association']
            row['association_status'] = assoc['status']
            if assoc['targets']:
                row['links'] = [{k: v for k, v in t.items() if k != 'main_label' and v is not None}
                                for t in assoc['targets']]
        rows.append(row)
    # Unassigned labels remain context, never create new targets.
    unassigned = []
    for path, block in [('main', visual['main_spectrum'])] + [(z['inset_id'], z) for z in visual['Inset']['insets']]:
        if block['unassigned_peak_labels']:
            unassigned.append({'region': path, 'labels': block['unassigned_peak_labels']})
    return {'spectrum_type': visual['spectrum_type'], 'objects': rows,
            'evidence': evidence, 'unassigned_labels': unassigned}



# Public reusable helpers for future spectrum adapters.
make_local_evidence = _make_wire_input
object_image_quotes = _image_quotes
source_quote = _source_quote
repair_image_quote = _repair_image_quote
