"""PXRD adapter integration and evidence tests. Synthetic inputs, no API/GPU."""
import tempfile
import unittest
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import fitz

import PXRD as px
from specextra_common import (VISUAL_SCHEMA, LOCAL, FINAL, VISUAL, ROOT_NAME, MANIFEST,
    VERSION, read_json, write_json, digest, iter_spectra, validate_preserved, object_nodes)
from Step_5_Spectrum_materialization import run_stage5
from Step_6_Spectrum_merged_extraction import run_stage6
from Step_7_Chemical_entity_evidence_retrieval import run_stage7
from Step_8_Chemical_entity_and_ligand_restoration import run_stage8
from Step_9_Spectrum_card_generation import run_stage9
import SpecExtra_framework as fw
from test_offline import PNG, trace, peak

CAPTION='PXRD patterns: sample A (measured); sample B (simulated). The (100) reflection is marked for sample A.'
ARTICLE=[
    'PXRD patterns were collected using Cu Kalpha radiation.',
    'Sample A is Example-MOF-A. The unit cell of sample A has a = 12.30 angstrom; space group P1.',
    'Sample B is Example-MOF-B. The simulated reference for sample B has a = 14.20 angstrom; CCDC 1234567.',
]


def visual():
    a=trace('trace_1','sample A',[peak(1,'(100)')]); a['trace_role']='experimental'
    b=trace('trace_2','sample B',[peak(1,'(110)')]); b['trace_role']='simulated'
    return dict(spectrum_type='PXRD',panel_label='a',panel_type='full_spectrum',visible_identity_labels=[],
                main_spectrum={'trace_count':2,'traces':[a,b],'unassigned_peak_labels':[]},
                Inset={'inset_count':0,'insets':[]})


def field(name,value,ref,quote):
    return dict(field=name,value=value,evidence=[dict(ref_id=ref,quote=quote)])


class MockLLM:
    signature=['mock-pxrd-v1']
    def __init__(self): self.calls=[]
    def call(self,prompt,payload,schema,validator,**kwargs):
        if schema==VISUAL_SCHEMA:
            assert prompt==px.VISION_PROMPT and kwargs.get('image')
            assert set(payload)=={'spectrum_type','task'}
            result=visual()
        elif schema==px.LOCAL_SCHEMA:
            assert not kwargs.get('image'); rows=[]
            for o in payload['objects']:
                fields=[]; path=o['path']
                if path in ('main/trace_1','main/trace_2'):
                    text='sample A' if path.endswith('1') else 'sample B'
                    fields=[field('sample_label',text,o['image_refs'][0],text)]
                elif o['kind']=='peak':
                    text='(100)' if 'trace_1' in path else '(110)'
                    fields=[field('miller_index',text,o['label_ref'],text)]
                rows.append({'id':o['id'],'fields':fields})
            result={'resolutions':rows}
        elif schema==px.FULL_SCHEMA:
            assert not kwargs.get('image'); rows=[]
            for e in payload['entities']:
                path=e['occurrence']['object_id']; fields=[]
                if path=='panel':
                    m=next(m for m in e['matches'] if m['match_kind']=='methods')
                    fields=[field('radiation_source','Cu Kalpha',m['id'],ARTICLE[0])]
                elif path=='main/trace_1':
                    m=next(m for m in e['matches'] if m['match_kind']=='material' and ARTICLE[1] in m['text'])
                    fields=[field('material_name','Example-MOF-A',m['id'],ARTICLE[1]),
                            field('lattice_a','12.30 angstrom',m['id'],ARTICLE[1]),
                            field('space_group','P1',m['id'],ARTICLE[1])]
                elif path=='main/trace_2':
                    m=next(m for m in e['matches'] if m['match_kind']=='material' and ARTICLE[2] in m['text'])
                    fields=[field('material_name','Example-MOF-B',m['id'],ARTICLE[2]),
                            field('reference_lattice_a','14.20 angstrom',m['id'],ARTICLE[2]),
                            field('reference_identifier','CCDC 1234567',m['id'],ARTICLE[2])]
                rows.append({'entity_id':e['entity_id'],'fields':fields})
            result={'resolutions':rows}
        else: raise AssertionError('Unexpected schema')
        validator(result); self.calls.append({'prompt_tokens':10,'completion_tokens':5,'seconds':0.01}); return result


class PXRDTests(unittest.TestCase):
    def fixture(self,root):
        pdf=root/'test.pdf'; doc=fitz.open()
        for line in ARTICLE:
            page=doc.new_page(width=900,height=500); page.insert_text((50,100),line,fontsize=11)
        doc.save(pdf);doc.close()
        f=root/'figure_0001';f.mkdir();(f/'figure.png').write_bytes(PNG)
        (f/'caption.txt').write_text(CAPTION,encoding='utf8');(f/'related_text.txt').write_text('',encoding='utf8')
        write_json(f/'results.json',{'type':{'figure.png':'PXRD'}})
        self.assertEqual(run_stage5(root)['total'],1)
        return pdf,root/ROOT_NAME

    def test_pipeline_and_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);pdf,s=self.fixture(root); llm=MockLLM()
            self.assertEqual(run_stage6(s,llm),1)
            evidence,streams=run_stage7(s,pdf)
            self.assertEqual(len(evidence['materials']),3)
            self.assertEqual(run_stage8(s,evidence,streams,llm),1)
            folder=next(iter(iter_spectra(s)))[1];v=read_json(folder/VISUAL); local=read_json(folder/LOCAL); final=read_json(folder/FINAL)
            validate_preserved(v,local);validate_preserved(local,final)
            nodes=dict(object_nodes(final))
            a=nodes['main/trace_1']['pxrd_information']['fields'];b=nodes['main/trace_2']['pxrd_information']['fields']
            self.assertEqual(a['material_name']['value'],'Example-MOF-A')
            self.assertEqual(b['material_name']['value'],'Example-MOF-B')
            self.assertEqual(a['lattice_a']['value'],'12.30 angstrom')
            self.assertEqual(b['reference_lattice_a']['value'],'14.20 angstrom')
            self.assertNotIn('lattice_a',b);self.assertNotIn('reference_lattice_a',a)
            self.assertEqual(nodes['main/trace_1/peak_1']['pxrd_information']['fields']['miller_index']['value'],'(100)')
            self.assertIsNone(nodes['main/trace_1/peak_1']['observed_formula'])
            self.assertEqual(nodes['panel']['pxrd_information']['fields']['radiation_source']['value'],'Cu Kalpha')
            self.assertEqual(len(llm.calls),3)
            self.assertEqual(run_stage9(root,source_pdf=pdf.name)['card_count'],1)
            html=(folder/'spectrum_card.html').read_text(); self.assertIn('Example-MOF-A',html);self.assertIn('Reference cell a',html)
            class NoCalls(MockLLM):
                def call(self,*a,**k):raise AssertionError('Unexpected LLM call')
            self.assertEqual(run_stage6(s,NoCalls()),1); self.assertEqual(run_stage8(s,evidence,streams,NoCalls()),1)
            self.assertEqual(final,read_json(folder/FINAL))
            # Stored snippets must actually belong to the article provided to Step 8.
            corrupt=deepcopy(evidence);corrupt['materials'][0]['matches'][0]['text']='fake article evidence'
            with self.assertRaisesRegex(ValueError,'not present'):
                run_stage8(s,corrupt,streams,NoCalls())

    def test_evidence_validation(self):
        sources={1:{'source':'image','text':'(100)'},2:{'source':'caption','text':'sample A'}}
        good=px._decode_fields([field('miller_index','(100)',1,'(100)')],sources,px.PEAK_FIELDS)
        self.assertIn('miller_index',good)
        for bad in [field('miller_index','(110)',1,'(110)'),field('miller_index','(100)',3,'(100)'),
                    field('material_formula','sample A',2,'sample A'),field('miller_index','(110)',1,'(100)')]:
            with self.assertRaises(ValueError):px._decode_fields([bad],sources,px.PEAK_FIELDS)

    def test_alias_retrieval_and_scope(self):
        streams=[{'page':1,'region':'body','text':'Sample 1 is Example–MOF. Unit cell data are shown.'},
                 {'page':2,'region':'body','text':'112 123 100 1 2 3'},
                 {'page':3,'region':'body','text':'A diffraction pattern for sample 11 was recorded.'}]
        e={'terms':['1'],'object_kind':'trace'}
        hits=px.retrieve_evidence(streams,e)
        self.assertEqual([x['page'] for x in hits],[1]);self.assertIn('Example–MOF',hits[0]['text'])
        self.assertIsNone(px._term('(100)'));self.assertIsNone(px._term('Calculated'))

    def test_conflict_preserved(self):
        l={'lattice_a':{'value':'12 Å','evidence':[]}};f={'lattice_a':{'value':'13 Å','evidence':[]}}
        final=px._merge(l,f,'material_1')
        self.assertEqual(final['status'],'CONFLICT');self.assertNotIn('lattice_a',final['fields'])
        self.assertEqual(final['conflicts']['lattice_a']['local']['value'],'12 Å')
        self.assertEqual(l['lattice_a']['value'],'12 Å')

    def test_main_real_adapter_resume(self):
        class MainMock(MockLLM):
            make_signature=staticmethod(fw.LLM.make_signature)
            instances=[]
            def __init__(self,api_key,base_url,model,timeout=180,max_tokens=16000):
                super().__init__(); self.signature=self.make_signature(base_url,model,max_tokens);self.instances.append(self)
        with tempfile.TemporaryDirectory() as td, patch.object(fw,'LLM',MainMock):
            root=Path(td)/'result';root.mkdir();pdf,s=self.fixture(root)
            moved=Path(td)/'test.pdf';pdf.replace(moved);pdf=moved
            original=(s/MANIFEST).read_bytes()
            write_json(root/fw.STATE_NAME,{'schema_version':VERSION,'pdf_hash':digest(pdf.read_bytes()),'completed_step':5,'status':'PREPROCESSED','steps':{}})
            kwargs={'target_types':['PXRD'],'metachat_api_key':'offline-test-key','metachat_base_url':'https://example.invalid/v1','model':'mock'}
            result=fw.run_single_paper(pdf,root,**kwargs);self.assertEqual(result['status'],'COMPLETED',result)
            work=root/fw.ANALYSIS_DIR/'PXRD'; self.assertEqual(read_json(work/fw.RESULT_NAME)['counts']['PXRD'],1)
            self.assertEqual((s/MANIFEST).read_bytes(),original)
            self.assertEqual(fw.run_single_paper(pdf,root,**kwargs)['status'],'SKIPPED_COMPLETED')
            self.assertEqual(len(MainMock.instances),1)

if __name__=='__main__':unittest.main()
