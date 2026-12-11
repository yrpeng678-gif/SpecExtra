"""Regenerate existing PXRD cards without API calls or rerunning Steps 1–8."""
from pathlib import Path
import os
from release_config import PROJECT_ROOT
import argparse
from specextra_common import ROOT_NAME, MANIFEST, FINAL, iter_spectra, read_json
from Step_9_Spectrum_card_generation import run_stage9, card_renderer_version, cards_current
from spectrum_adapters import get_adapter

# Run directly in PyCharm; accepts a batch output directory, one paper directory,
# or a specific _TYPE_ANALYSIS/PXRD workspace.
OUTPUT_ROOT = os.getenv("SPECEXTRA_OUTPUT_ROOT", str(PROJECT_ROOT / "outputs"))


def refresh(output_root):
    adapter=get_adapter('PXRD')
    version=card_renderer_version(adapter)
    print('[PXRD CARD]',version, '|',adapter.__file__)
    root=Path(output_root).resolve()
    if not root.is_dir(): raise FileNotFoundError(root)
    manifests=set(root.rglob(MANIFEST))
    workspaces=[]
    for manifest in sorted(manifests):
        if manifest.parent.name != ROOT_NAME: continue
        work=manifest.parent.parent
        rows=read_json(manifest).get('spectra',[])
        if not rows or {r['spectrum_type'] for r in rows}!={'PXRD'}: continue
        workspaces.append(work)
    if not workspaces:
        print('[INFO] No PXRD-only analysis workspace found.'); return 0
    total=0; failed=0
    for work in workspaces:
        try:
            entries=list(iter_spectra(work/ROOT_NAME))
            if any(not (folder/FINAL).is_file() or not (folder/'spectrum.png').is_file() for _,folder in entries):
                print('[SKIP] Incomplete Step 8:',work); continue
            result_file=work/'SpecExtra_result.json'
            paper=read_json(result_file).get('source_pdf') if result_file.is_file() else None
            if not paper and work.parent.name=='_TYPE_ANALYSIS':
                paper=work.parent.parent.name.removesuffix('_SpecExtra13')
            result=run_stage9(work,source_pdf=paper,adapter=adapter)
            if not cards_current(work,adapter):
                raise RuntimeError('New PXRD HTML marker missing: '+str(work))
            total+=result['card_count']
        except Exception as exc:
            failed+=1; print('[FAILED]',work,type(exc).__name__,str(exc))
    print(f'[FINISHED] {total} PXRD cards regenerated; {failed} failed workspaces; no LLM calls.')
    if failed: raise SystemExit(1)
    return total

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output_root',nargs='?',default=OUTPUT_ROOT)
    refresh(p.parse_args().output_root)
