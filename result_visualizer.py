"""Read-only stage result index. Uses the actual SpecExtra output contracts."""
from pathlib import Path
import json
from dataclasses import dataclass, field

STATE = '_PIPELINE_STATE.json'
ANALYSIS = '_TYPE_ANALYSIS'
MANIFEST = '_SPECTRUM_SUMMARY.json'
TYPES = ('MS','UV_VIS','TRANSIENT_ABSORPTION','NMR','PL','XPS','CD','PXRD','IR','LIFETIME_DECAY','EPR','AES','RAMAN')
STEPS = ('Figure and Caption Extraction','Image Classification and Subfigure Segmentation','Spectrum Type Identification','Relevant Text Extraction','Spectrum Entry Construction','Joint Spectral Analysis','Full-Text Evidence Retrieval','Chemical Information Reconstruction','Spectrum Data Cards')
PAGES = ('All Figures & Captions','Figures & Subfigures','Classified Spectra','Spectra & Source Text','Chemical Records','Results')


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError, UnicodeError):
        return None


def read_text(path, limit=300000):
    try:
        with Path(path).open(encoding='utf-8-sig', errors='replace') as stream:
            text = stream.read(limit + 1)
        return text[:limit] + ('\n[Preview truncated. Open the original file.]' if len(text)>limit else '')
    except OSError:
        return ''


def dict_json(path):
    value = read_json(path)
    return value if isinstance(value, dict) else {}


def safe_child(root, *parts):
    """Reject path traversal in output metadata."""
    root = Path(root).resolve()
    try:
        path = root.joinpath(*map(str, parts)).resolve()
        return path if path.is_relative_to(root) else None
    except (OSError, ValueError, TypeError):
        return None


def discover_papers(root):
    if not root or not Path(root).is_dir():
        return []
    root = Path(root).resolve()
    if (root / STATE).is_file() or any(root.glob('figure_*/figure.png')):
        return [root]
    # Batch results: ignore type-specific and report directories.
    import os
    papers = []
    for current, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in (ANALYSIS, 'Spectra', '_BATCH_RUNS') and not d.startswith('figure_')]
        if STATE in files:
            papers.append(Path(current)); dirs[:] = []
    return sorted(papers)


@dataclass
class Record:
    key: str
    title: str
    kind: str = ''
    image: Path | None = None
    images: list = field(default_factory=list)
    documents: list = field(default_factory=list)  # (label, path)
    notes: str = ''
    pdf: Path | None = None
    page: int | None = None  # one-based, only if explicitly saved
    bbox: list | None = None
    html: Path | None = None


def present(*pairs):
    return [(name, p) for name,p in pairs if p.is_file()]


def figure_records(root, stage):
    root = Path(root)
    state = dict_json(root / STATE)
    meta = dict_json(root / '_GUI_FIGURE_INDEX.json').get('figures', {})
    if not isinstance(meta, dict): meta = {}
    pdf = Path(state['pdf']) if isinstance(state.get('pdf'),str) else None
    records = []
    for folder in sorted(root.glob('figure_*')):
        image = folder / 'figure.png'
        if not image.is_file(): continue
        info = dict_json(folder / 'results.json')
        m = meta.get(folder.name, {})
        if not isinstance(m,dict): m={}
        docs = present(('Caption',folder/'caption.txt'),('Main Text',folder/'related_text.txt'),('Original Classification JSON',folder/'results.json'))
        if stage == 0:
            page = m.get('figure_page')
            records.append(Record(folder.name,folder.name,'Image',image,documents=docs[:1] if docs and docs[0][0]=='Caption' else [],notes='Source page: '+str(page) if page else 'The previous run did not save the original page number; no page number is inferred.',pdf=pdf,page=page if isinstance(page,int) and page>0 else None,bbox=m.get('figure_bbox_pdf')))
        elif stage == 1:
            classification = info.get('single_composite_classification')
            if not isinstance(classification,dict): continue
            seg = info.get('subfigure_segmentation',{})
            names = seg.get('files',[]) if isinstance(seg,dict) else []
            images = [p for name in names if isinstance(name,str) and (p:=safe_child(folder,name)) and p.is_file()]
            kind = str(classification.get('result','Not recorded'))
            confidence = classification.get('confidence')
            notes = f'Image category: {kind}\nValid subfigures in the manifest: {len(images)}'
            notes += f'\nConfidence: {confidence}' if confidence is not None else '\nThe original results did not include a confidence score.'
            records.append(Record(folder.name,folder.name,kind,image,images,docs,notes))
        elif stage == 2:
            types = info.get('type',{})
            if not isinstance(types,dict): continue
            for name,kind in sorted(types.items()):
                p = safe_child(folder,name)
                if p and p.is_file():
                    records.append(Record(folder.name+'/'+name,folder.name+' / '+name,str(kind),p,documents=docs,notes='Classification label: '+str(kind)))
    return records


def manifest_records(work):
    spectra = Path(work)/'Spectra'
    manifest = dict_json(spectra/MANIFEST)
    rows = manifest.get('spectra',[])
    if not isinstance(rows,list): return
    for row in rows:
        if not isinstance(row,dict): continue
        typ,sid = row.get('spectrum_type'),row.get('spectrum_id')
        if typ not in TYPES or not isinstance(sid,str): continue
        folder = safe_child(spectra,typ,sid)
        if folder and (folder/'spectrum.png').is_file():
            yield row, folder


def type_workspace(root, typ):
    # Matches SpecExtra_framework.type_dir_name exactly.
    return Path(root)/ANALYSIS/''.join(c for c in typ.casefold() if c.isalnum()).upper()


def stage_records(root, stage):
    root = Path(root)
    if stage < 3: return figure_records(root,stage)
    records=[]
    if stage==3:
        for row,folder in manifest_records(root):
            records.append(Record(row['spectrum_id'],row['spectrum_id'],row['spectrum_type'],folder/'spectrum.png',documents=present(('Caption',folder/'caption.txt'),('Main Text',folder/'related_text.txt'),('Source Record',folder/'source_info.json')),notes=f"Source image: {row.get('source_figure_folder','Not recorded')} / {row.get('source_image','Not recorded')}"))
        # Step 4 may have finished before the Step 5 manifest exists.
        if not records and not (root/'Spectra'/MANIFEST).is_file():
            for r in figure_records(root,2):
                if r.kind in TYPES and any(n=='Main Text' for n,_ in r.documents): records.append(r)
        return records
    for typ in TYPES:
        work=type_workspace(root,typ)
        spectra=work/'Spectra'
        for row,folder in manifest_records(work):
            docs=present(('Step 6 · Visual Information',folder/'spectrum_visual_information.json'),('Step 6 · Local Chemical Parsing',folder/'local_formula_resolution.json'),('Step 7 · Full-Text Evidence (Type Level)',spectra/'chemical_evidence.json'),('Step 8 · Reconstruction Results',folder/'restored_chemical_information.json'),('Step 8 · Chemical Entities (Type Level)',spectra/'chemical_resolution.json'))
            html=folder/'spectrum_card.html'
            if stage==4 and not docs: continue
            if stage==5 and not html.is_file(): continue
            state=dict_json(work/STATE)
            notes='Type workspace: '+typ+'\nStatus: '+str(state.get('status','Not recorded'))+'; Completed step: '+str(state.get('completed_step','Not recorded'))+'\nFiles may originate from earlier runs. Check the pipeline status.'
            docs+=present(('Caption',folder/'caption.txt'),('Main Text',folder/'related_text.txt'),('Source Record',folder/'source_info.json'))
            records.append(Record(typ+'/'+row['spectrum_id'],row['spectrum_id'],typ,folder/'spectrum.png',documents=docs,notes=notes,html=html if html.is_file() else None))
    return records


def focused_records(records, selected_types=None):
    """None displays all records; an empty selection displays no target type."""
    if selected_types is None:
        return list(records)
    chosen = set(selected_types)
    return [record for record in records if record.kind in chosen]


def count_data_cards(root, selected_types=None):
    chosen = set(TYPES) if selected_types is None else set(selected_types)
    if not chosen:
        return 0
    return sum(1 for paper in discover_papers(root)
               for typ in TYPES if typ in chosen
               for row, folder in manifest_records(type_workspace(paper, typ))
               if row['spectrum_type'] == typ and (folder / 'spectrum_card.html').is_file())


def step_status(state, step, active=False):
    if not state: return 'Not Started'
    completed=state.get('completed_step',0)
    if not isinstance(completed,int): return 'Unknown'
    status=state.get('status')
    if status=='FAILED' and state.get('failed_step')==step: return 'Failed'
    if step<=completed: return 'Completed'
    if status in ('NO_FIGURES','NO_TARGET_SPECTRA'): return 'No target / Skipped'
    if status=='RUNNING' and step==completed+1: return 'Processing' if active else 'Incomplete (previous run)'
    return 'Pending'


def status_rows(root,active=False,selected_types=()):
    root=Path(root)
    common=dict_json(root/STATE)
    rows=[('Shared Pipeline',i,step_status(common,i,active)) for i in range(1,6)]
    manifest=dict_json(root/'Spectra'/MANIFEST)
    counts=manifest.get('counts',{})
    if not isinstance(counts,dict): counts={}
    for typ in TYPES:
        state=dict_json(type_workspace(root,typ)/STATE)
        if not state and typ not in selected_types: continue
        for i in range(6,10):
            status=step_status(state,i,active)
            if not state and manifest and counts.get(typ)==0: status='No target / Skipped'
            rows.append((typ,i,status))
    return rows
