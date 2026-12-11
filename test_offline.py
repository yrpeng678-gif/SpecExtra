"""Offline regression: real PDF text retrieval, mocked LLM, no network/model weights."""
import os
import tempfile
import unittest
from pathlib import Path
from copy import deepcopy
import base64
import json
from unittest.mock import patch
from specextra_common import *
from Step_5_Spectrum_materialization import run_stage5
from Step_6_Spectrum_merged_extraction import run_stage6
from Step_7_Chemical_entity_evidence_retrieval import run_stage7
from Step_8_Chemical_entity_and_ligand_restoration import run_stage8
from Step_9_Spectrum_card_generation import run_stage9
try:
    import MS as ms
    from spectrum_adapters import get_adapter
    import SpecExtra_framework as framework
except ImportError:
    # Also run this exact fixture against the unmodified source for comparison.
    import Step_8_Chemical_entity_and_ligand_restoration as ms
    framework = None
from Step_6_Spectrum_merged_extraction import VISION_SYSTEM_PROMPT
if framework:
    WIRE_SCHEMA = ms.WIRE_SCHEMA
else:
    from Step_6_Spectrum_merged_extraction import WIRE_SCHEMA

PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aRZkAAAAASUVORK5CYII=')


def peak(i,label,formula=None):
    return dict(peak_id=f'peak_{i}',raw_label=label,observed_x_value=None,observed_x_unit=None,observed_formula=formula,evidence={'image':'visible annotation'})


def trace(id,label,peaks):
    return dict(trace_id=id,trace_label=label,color='blue',line_style='solid',trace_role='unknown',relative_position='main',peak_count=len(peaks),peaks=peaks)


def visual(t):
    label='[X(C60)4]3-'
    return dict(spectrum_type=t,panel_label='a',panel_type='full_spectrum',visible_identity_labels=[],main_spectrum={'trace_count':2,'traces':[trace('trace_1','Sample A',[peak(1,label,label)]),trace('trace_2','Sample B',[peak(1,'450')])],'unassigned_peak_labels':[]},Inset={'inset_count':1,'insets':[{'inset_id':'inset_1','inset_type':'zoomed_spectrum','visible_labels':[],'label_association':{'status':'linked','targets':[{'association_type':'labelled_peak','main_label':label,'linked_main_trace_id':'trace_1','linked_main_peak_id':'peak_1','evidence':'visible arrow'}]},'trace_count':1,'traces':[trace('inset_trace_1','Calculated',[peak(1,'[Au25(PET)18]-','[Au25(PET)18]-')])],'unassigned_peak_labels':[]}]})


class MockLLM:
    signature=['mock-v2']
    def __init__(self): self.calls=[]
    def call(self,prompt,payload,schema,validator,**kwargs):
        if schema==VISUAL_SCHEMA:
            assert prompt == VISION_SYSTEM_PROMPT
            assert set(payload)=={'spectrum_type','task'} and kwargs.get('image')
            result=visual(payload['spectrum_type'])
        elif schema==WIRE_SCHEMA:
            assert not kwargs.get('image')
            rows=[]
            for o in payload['objects']:
                k=o['path']; r=dict(id=o['id'],status='N')
                if k=='main/trace_1/peak_1': r.update(status='F',formula='[{A1}(C60)4]3-',method='A',aliases=[dict(term='X',kind='partial_formula')],refs=[o['printed_formula_ref']])
                if k=='inset_1/inset_trace_1/peak_1': r.update(status='D',formula='[Au25(PET)18]-',refs=[o['printed_formula_ref']])
                rows.append(r)
            result={'resolutions':rows}
        elif schema==ms.ALIAS_SCHEMA:
            result={'resolutions':[dict(entity_id=e['entity_id'],status='CONFIRMED',replacement='Ag29(BDT)12',evidence=[dict(page=e['matches'][0]['page'],text='X = Ag29(BDT)12')]) for e in payload['entities']]}
        elif schema==ms.DISCOVERY_SCHEMA:
            rows=[]
            for e in payload['entities']:
                abbr='BDT' if 'BDT' in e['formula'] else 'PET'; rows.append(dict(formula_id=e['formula_id'],status='IDENTIFIED',template=e['formula'].replace(abbr,'{L1}'),ligands=[dict(placeholder='{L1}',abbreviation=abbr)]))
            result={'resolutions':rows}
        elif schema==ms.LIGAND_ID_SCHEMA:
            rows=[]
            for e in payload['entities']:
                a=e['abbreviation']; f,frag=('C6H6S2','C6H4S2') if a=='BDT' else ('C8H10S','C8H9S')
                matches=[m['match_id'] for m in payload['evidence'] if m['match_id'] in e['allowed_match_ids'] and a+' = '+frag in m['text']]
                assert matches, (a,payload)
                rows.append(dict(ligand_id=e['ligand_id'],status='CONFIRMED',full_name=a,free_ligand_formula=f,coordinated_fragment_formula=frag,ligand_type='X-type',denticity=2 if a=='BDT' else 1,identity_match_ids=matches[:1],state_match_ids=matches[:1]))
            result={'resolutions':rows}
        else: raise AssertionError('Unexpected schema')
        validator(result); self.calls.append({'prompt_tokens':10,'completion_tokens':5,'seconds':0.01}); return result


class TestPipeline(unittest.TestCase):
    def test_parser(self):
        self.assertEqual(ms.split_formula_charge('NH4+'),('NH4',1))
        self.assertEqual(ms.split_formula_charge('[Ag29(BDT)12]3-'),('[Ag29(BDT)12]',-3))
        self.assertEqual(ms.split_formula_charge('NH₄⁺'),('NH4',1))
        self.assertEqual(ms.parse_neutral('CuSO4·5H2O'),{'Cu':1,'S':1,'O':9,'H':10})
        for f in ['Ag25(HT)18','Ag29(BDT)12','Ag25(SR)18','Ag25(PPh3)2','Ag0']:
            with self.assertRaises(ValueError): ms.parse_neutral(f)
    def test_links(self):
        d=visual('MS'); validate_visual(d,'MS'); d['Inset']['insets'][0]['label_association']['targets'][0]['linked_main_trace_id']='trace_2'
        with self.assertRaises(ValueError): validate_visual(d,'MS')
    def test_full(self):
        import fitz
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); pdf=root/'test.pdf'; doc=fitz.open(); p=doc.new_page(); p.insert_text((72,100),'X = Ag29(BDT)12; BDT = C6H4S2; PET = C8H9S.'); doc.save(pdf); doc.close()
            f=root/'figure_0001'; f.mkdir(); (f/'figure.png').write_bytes(PNG); (f/'caption.txt').write_text('Mock caption'); (f/'related_text.txt').write_text('Mock related text'); write_json(f/'results.json',{'type':{'figure.png':'MS'}})
            self.assertEqual(run_stage5(root)['total'],1); s=root/ROOT_NAME; llm=MockLLM(); self.assertEqual(run_stage6(s,llm),1)
            evidence,streams=run_stage7(s,pdf); self.assertEqual(len(evidence['aliases']),1); self.assertEqual(run_stage8(s,evidence,streams,llm),1)
            outputs={}
            for row,folder in iter_spectra(s):
                v=read_json(folder/VISUAL); local=read_json(folder/LOCAL); a=read_json(folder/ms.ALIAS_STAGE); l=read_json(folder/ms.LIGAND_STAGE); f=read_json(folder/FINAL)
                for prev,nxt in zip((v,local,a,l),(local,a,l,f)): validate_preserved(prev,nxt)
                nodes=dict(object_nodes(f)); c=nodes['main/trace_1/peak_1']['chemical_information']['elemental_composition']; self.assertEqual(c['element_counts'],{'Ag':29,'C':312,'H':48,'S':24}); self.assertEqual(c['charge'],-3)
                c=nodes['inset_1/inset_trace_1/peak_1']['chemical_information']['elemental_composition']; self.assertEqual(c['element_counts'],{'Au':25,'C':144,'H':162,'S':18}); self.assertEqual(c['charge'],-1)
                self.assertIsNone(nodes['main/trace_2/peak_1']['chemical_information']['formula_restoration']['molecular_formula'])
                outputs.update({n:read_json(folder/n) for n in (VISUAL,LOCAL,ms.ALIAS_STAGE,ms.LIGAND_STAGE,FINAL)})
                outputs['visual_cache']=read_json(folder/'_cache_visual.json'); outputs['local_cache']=read_json(folder/'_cache_local.json')
            self.assertEqual(len(read_json(s/'chemical_resolution.json')['ligands']),2)
            self.assertEqual(run_stage9(root,source_pdf='test.pdf')['card_count'],1)
            card=next(iter(iter_spectra(s)))[1]/'spectrum_card.html'; self.assertIn('Ligands (1)',card.read_text())
            outputs['card']=card.read_text(); outputs['chemical_resolution']=read_json(s/'chemical_resolution.json'); outputs['evidence']=evidence
            class FailLLM(MockLLM):
                def call(self,*a,**k): raise AssertionError('Expected cache reuse')
            self.assertEqual(run_stage6(s,FailLLM()),1); self.assertEqual(run_stage8(s,evidence,streams,FailLLM()),1)
            if os.environ.get('REGRESSION_OUTPUT'):
                write_json(os.environ['REGRESSION_OUTPUT'],outputs)
    @unittest.skipIf(framework is None,'Refactored framework only')
    def test_main_dispatch_and_resume(self):
        """Exercise one real MS adapter plus a test-only stub for an independent type."""
        import fitz
        import sys
        from types import ModuleType
        from spectrum_adapters import ADAPTERS
        stub=ModuleType('_TEST_ONLY_PXRD')
        stub.SPECTRUM_TYPE='PXRD'; stub.ADAPTER_VERSION='test-only'
        stub.EVIDENCE_GROUP='samples'; stub.EVIDENCE_ID_PREFIX='sample'; stub.VISION_PROMPT=None
        # The production PXRD renderer now requires a versioned card_body hook.
        from Step_9_Spectrum_card_generation import PXRD_CARD_MIN_VERSION
        stub.CARD_RENDER_VERSION = PXRD_CARD_MIN_VERSION
        stub.card_body = lambda data, folder, image_html, caption, related: image_html + '<div>TEST STUB ONLY</div>'
        stub.resolve_local=lambda folder, visual, caption, related, llm, overwrite=False: {**visual,'test_stub':True}
        stub.evidence_requests=lambda row,data: iter(())
        stub.retrieve_evidence=lambda streams,entity,normalized=None: []
        def restore(root,evidence,streams,llm,overwrite=False):
            entries=list(iter_spectra(root))
            for row,folder in entries:
                write_json(folder/FINAL,{**read_json(folder/LOCAL),'test_restored':True})
            write_json(root/'chemical_resolution.json',{'test_stub':True})
            return len(entries)
        stub.restore_fulltext=restore; stub.chemical_html=lambda node: '<div>TEST STUB ONLY</div>'
        class MainMock(MockLLM):
            make_signature=staticmethod(framework.LLM.make_signature)
            instances=[]
            def __init__(self,api_key,base_url,model,timeout=180,max_tokens=16000):
                super().__init__(); self.signature=self.make_signature(base_url,model,max_tokens); self.instances.append(self)
        with tempfile.TemporaryDirectory() as td, patch.dict(ADAPTERS,{'PXRD':'_TEST_ONLY_PXRD'}), patch.dict(sys.modules,{'_TEST_ONLY_PXRD':stub}), patch.object(framework,'LLM',MainMock):
            base=Path(td); pdf=base/'sample.pdf'; doc=fitz.open(); page=doc.new_page(); page.insert_text((72,100),'X = Ag29(BDT)12; BDT = C6H4S2; PET = C8H9S.'); doc.save(pdf); doc.close()
            root=base/'result'; root.mkdir()
            for i,typ in enumerate(('MS','PXRD'),1):
                f=root/f'figure_{i:04d}'; f.mkdir(); (f/'figure.png').write_bytes(PNG); (f/'caption.txt').write_text('Mock caption'); (f/'related_text.txt').write_text('Mock text'); write_json(f/'results.json',{'type':{'figure.png':typ}})
            self.assertEqual(run_stage5(root)['total'],2)
            manifest_path=root/ROOT_NAME/MANIFEST; original_manifest=manifest_path.read_bytes()
            write_json(root/framework.STATE_NAME,{'schema_version':VERSION,'pdf_hash':digest(pdf.read_bytes()),'completed_step':5,'status':'PREPROCESSED','steps':{}})
            kwargs={'metachat_api_key':'offline-test-key','metachat_base_url':'https://example.invalid/v1','model':'mock','target_types':['MS','PXRD']}
            result=framework.run_single_paper(pdf,root,**kwargs)
            self.assertEqual(result['status'],'COMPLETED',result)
            self.assertEqual(result['selected_spectra'],2)
            self.assertEqual(manifest_path.read_bytes(),original_manifest)
            ms_work=root/framework.ANALYSIS_DIR/'MS'; pxrd_work=root/framework.ANALYSIS_DIR/'PXRD'
            self.assertEqual(read_json(ms_work/framework.RESULT_NAME)['counts']['MS'],1)
            self.assertEqual(read_json(pxrd_work/framework.RESULT_NAME)['counts']['PXRD'],1)
            self.assertTrue(read_json(pxrd_work/framework.RESULT_NAME)['chemical_entities']['test_stub'])
            self.assertEqual(len(MainMock.instances),2)
            # Both type workspaces must be resumed without calling the LLM again.
            second=framework.run_single_paper(pdf,root,**kwargs)
            self.assertEqual(second['status'],'SKIPPED_COMPLETED'); self.assertEqual(len(MainMock.instances),2)
            # Accept the original batch signature as a compatible MS checkpoint.
            state=read_json(ms_work/framework.STATE_NAME); state.pop('analysis_signature'); state.pop('adapter_version'); state['metachat_signature']=['https://example.invalid/v1','mock',False]; write_json(ms_work/framework.STATE_NAME,state)
            kwargs['target_types']=['MS']
            third=framework.run_single_paper(pdf,root,**kwargs)
            self.assertEqual(third['status'],'SKIPPED_COMPLETED'); self.assertEqual(len(MainMock.instances),2)

    @unittest.skipIf(framework is None,'Refactored framework only')
    def test_unregistered_and_multi_type_statistics(self):
        self.assertEqual(get_adapter('MS').SPECTRUM_TYPE,'MS')
        self.assertEqual(get_adapter('PXRD').SPECTRUM_TYPE,'PXRD')
        with self.assertRaisesRegex(ValueError,'UV_VIS'):
            get_adapter('UV_VIS')
        data={'total':2,'status':'COMPLETED','analysis_seconds':10,'llm_seconds':5,'api_calls':1,'input_tokens':100,'output_tokens':50,'calls_missing_usage':0,'calls_missing_timing':0,'first_analysis_step':6}
        metrics={'counts':{'MS':2,'PXRD':2},'type_metrics':{'MS':data,'PXRD':data},'post_classification_step_seconds':{'4':2,'5':1}}
        row=framework.paper_statistics({'pdf':'x','status':'COMPLETED'},metrics,1,2)
        total=framework.batch_totals([row],1,2)
        self.assertEqual(row['ms_timing_spectra'],0)
        self.assertEqual(row['pxrd_timing_spectra'],0)
        self.assertEqual(row['avg_analysis_seconds_per_pxrd'],5)
        self.assertEqual(total['pxrd_completed_spectra'],2)
        self.assertEqual(total['pxrd_estimated_cost_cny'],0.0002)

if __name__=='__main__': unittest.main()
