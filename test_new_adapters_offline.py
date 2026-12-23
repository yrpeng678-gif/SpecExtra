"""Run from the merged SpecExtra project; no API or GPU required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from specextra_common import TYPES, MANIFEST, LOCAL, FINAL, write_json, read_json, validate_preserved
from spectrum_adapters import get_adapter

class FakeLLM:
    signature='offline-fixture'
    def call(self,prompt,payload,schema,validator,**kwargs):
        rows=[]
        for r in payload['objects']:
            s=next((s for s in r['sources'] if 'SampleAlpha' in s['text']),None)
            fields=[dict(field='sample_label',value='SampleAlpha',source_id=s['id'],quote='SampleAlpha')] if s and r['anchors'] else []
            rows.append(dict(id=r['id'],fields=fields))
        data={'resolutions':rows}; validator(data); return data

for typ in TYPES:
    a=get_adapter(typ)
    if typ in ('MS','PXRD'): continue
    with TemporaryDirectory() as tmp:
        root=Path(tmp); sid=typ+'_001'; folder=root/typ/sid; folder.mkdir(parents=True)
        row={'spectrum_type':typ,'spectrum_id':sid}; write_json(root/MANIFEST,{'spectra':[row]})
        visual={'spectrum_type':typ,'panel_label':None,'panel_type':'full_spectrum','visible_identity_labels':['SampleAlpha'],'main_spectrum':{'trace_count':0,'traces':[],'unassigned_peak_labels':[]},'Inset':{'inset_count':0,'insets':[]}}
        llm=FakeLLM(); local=a.resolve_local(folder,visual,'SampleAlpha was measured.','',llm); validate_preserved(visual,local); write_json(folder/LOCAL,local)
        streams=[{'page':1,'region':'body','text':'SampleAlpha was measured at room temperature.'}]
        entities=[]
        for i,(_,entity,occ) in enumerate(a.evidence_requests(row,local),1):
            entities.append({'entity_id':str(i),**entity,'matches':a.retrieve_evidence(streams,entity),'occurrences':[occ]})
        assert a.restore_fulltext(root,{a.EVIDENCE_GROUP:entities},streams,llm)==1
        final=read_json(folder/FINAL); validate_preserved(local,final)
        assert final['spectroscopy_information']['fields']
        assert 'SampleAlpha' in a.chemical_html(final)
        # A foreign quote is rejected by the validator.
        class BadLLM(FakeLLM):
            def call(self,prompt,payload,schema,validator,**kwargs):
                data={'resolutions':[{'id':r['id'],'fields':[{'field':'sample_label','value':'Invented','source_id':'i1','quote':'Invented'}]} for r in payload['objects']]}
                validator(data); return data
        try: a.resolve_local(folder,visual,'','',BadLLM(),overwrite=True)
        except ValueError: pass
        else: raise AssertionError('Unsupported quote accepted')
        print(typ,'PASS')
