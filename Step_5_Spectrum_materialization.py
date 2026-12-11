"""Collect all 13 classified spectrum types; no image recropping."""
from pathlib import Path
import argparse, re, shutil
from specextra_common import *


def natural(s): return [int(x) if x.isdigit() else x.casefold() for x in re.split(r'(\d+)',s)]


def run_stage5(input_root):
    root=Path(input_root).resolve(); out=root/ROOT_NAME
    if not root.is_dir(): raise FileNotFoundError(root)
    rows=[]; counts={t:0 for t in TYPES}; warnings=[]; out.mkdir(exist_ok=True)
    folders=sorted((p for p in root.iterdir() if p.is_dir() and (p/'results.json').is_file()),key=lambda p:natural(p.name))
    if not folders: raise RuntimeError('没有发现 Step 2/3 的 Figure results.json。')
    for folder in folders:
        types=read_json(folder/'results.json').get('type')
        if not isinstance(types,dict): raise ValueError(f'Step 3 missing type: {folder}')
        for name,typ in sorted(types.items(),key=lambda x:natural(x[0])):
            if typ=='NON_SPECTRUM': continue
            if typ not in TYPES:
                warnings.append({'figure':folder.name,'image':name,'classification':typ}); continue
            image=folder/name
            if not image.is_file() or image.parent.resolve()!=folder.resolve(): raise FileNotFoundError(image)
            counts[typ]+=1; sid=f'{typ}_{counts[typ]:03d}'
            dest=out/typ/sid; dest.mkdir(parents=True,exist_ok=True)
            if image.suffix.lower()!='.png': raise ValueError(f'Expected PNG: {image}')
            shutil.copy2(image,dest/'spectrum.png')
            for f in ('caption.txt','related_text.txt'):
                (dest/f).write_text(read_text(folder/f),encoding='utf-8')
            row={'spectrum_id':sid,'spectrum_type':typ,'source_figure_folder':folder.name,'source_image':name,'image':'spectrum.png'}
            write_json(dest/'source_info.json',row); rows.append(row)
    result={'schema_version':VERSION,'counts':counts,'total':len(rows),'spectra':rows,'warnings':warnings}
    write_json(out/MANIFEST,result)
    # Existing folders are not recursively deleted; only manifest entries are active.
    print('[STEP 5]',len(rows),counts)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('input_root'); a=p.parse_args(); run_stage5(a.input_root)
