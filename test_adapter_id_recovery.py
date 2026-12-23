"""Regression tests for generic-adapter ID coverage. Offline; no API key/GPU required.

Optional real-run regression: set SPECEXTRA_TEST_RUN to an existing Test_01 directory.
All outputs are written to temporary folders, not the original run.
"""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from copy import deepcopy

from specextra_common import (LLM, objects, object_nodes, image_evidence_quotes,
                             check_ids, validate_preserved, read_json, read_text)
from spectrum_adapters import get_adapter


def visual(typ):
    def trace(i,label):
        return dict(trace_id=f'trace_{i}',trace_label=label,color=None,
                    line_style='solid',trace_role='unknown',relative_position=None,
                    peak_count=0,peaks=[])
    return dict(spectrum_type=typ,panel_label=None,panel_type='full_spectrum',
                visible_identity_labels=['SampleAlpha'],
                main_spectrum={'trace_count':4,'traces':[
                    trace(1,None),trace(2,'SampleBeta'),
                    trace(3,'SampleGamma'),trace(4,'SampleDelta')],
                    'unassigned_peak_labels':[]},
                Inset={'inset_count':0,'insets':[]})


class FixtureLLM:
    signature='fixture-id-recovery'
    def __init__(self,mode='valid'):
        self.mode=mode; self.requests=[]
    def call(self,prompt,payload,schema,validator,**kwargs):
        rows=payload['objects']; ids=[r['id'] for r in rows]
        assert ids==payload['required_ids']
        assert 'fields=[]' in prompt
        self.requests.append(ids)
        if len(rows)>1:
            assert kwargs.get('stop_on_validation_error') is True
        output=[]
        for r in rows:
            source=next((s for s in r['sources'] if s['source']=='image'),None)
            # Only use a real supplied object-local label as a mock record.
            fields=[dict(field='sample_label',value=source['text'],
                         source_id=source['id'],quote=source['text'])] if source else []
            output.append(dict(id=r['id'],fields=fields))
        if self.mode=='missing_single':
            output=[]
        if self.mode=='missing' and len(rows)>1 and len(self.requests)==1:
            output=output[:-1]
        if self.mode=='invalid' and len(rows)>1 and len(self.requests)==1:
            output[-1]['fields']=[dict(field='sample_label',value='Invented',
                source_id='foreign_source',quote='Invented')]
        if self.mode=='duplicate' and len(rows)>1 and len(self.requests)==1:
            output[-1]=deepcopy(output[0])
        if self.mode=='foreign' and len(rows)>1 and len(self.requests)==1:
            output[-1]['id']='foreign_object'
        if self.mode=='auth':
            raise RuntimeError('LLM JSON request failed after 3 attempts; last_error=AuthenticationError: invalid key')
        data={'resolutions':output}
        validator(data)
        return data


class AdapterIDTests(unittest.TestCase):
    def run_local(self,tmp,llm,overwrite=False,typ='NMR'):
        v=visual(typ)
        result=get_adapter(typ).resolve_local(Path(tmp),v,
                 'SampleAlpha and SampleBeta were measured.','',llm,overwrite)
        validate_preserved(v,result)
        self.assertEqual([x for x,_ in object_nodes(v)],[x for x,_ in object_nodes(result)])
        self.assertEqual(dict(object_nodes(result))['main/trace_1']['spectroscopy_local']['fields'],[])
        return result

    def test_missing_and_invalid_recover_only_needed(self):
        for mode in ('missing','invalid'):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                llm=FixtureLLM(mode)
                result=self.run_local(tmp,llm)
                self.assertEqual(len(llm.requests),2)
                self.assertEqual(llm.requests[1],[llm.requests[0][-1]])
                self.assertNotIn('main/trace_1',sum(llm.requests,[]))
                for oid,node in object_nodes(result):
                    if oid!='main/trace_1':
                        self.assertTrue(node['spectroscopy_local']['fields'])
                # Successful records are validated and cached by source+model+ID.
                cached_llm=FixtureLLM('auth')
                self.assertEqual(self.run_local(tmp,cached_llm),result)
                self.assertEqual(cached_llm.requests,[])
                with self.assertRaisesRegex(RuntimeError,'AuthenticationError'):
                    self.run_local(tmp,cached_llm,overwrite=True)

    def test_duplicate_and_foreign_split_without_accepting_bad_ids(self):
        for mode in ('duplicate','foreign'):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                llm=FixtureLLM(mode)
                result=self.run_local(tmp,llm)
                self.assertEqual(len(llm.requests),3)
                self.assertEqual(llm.requests[1]+llm.requests[2],llm.requests[0])
                self.assertEqual(set(dict(object_nodes(result))),set(dict(object_nodes(visual('NMR')))))

    def test_auth_failure_does_not_split(self):
        with TemporaryDirectory() as tmp:
            llm=FixtureLLM('auth')
            with self.assertRaisesRegex(RuntimeError,'AuthenticationError'):
                self.run_local(tmp,llm)
            self.assertEqual(len(llm.requests),1)

    def test_no_silent_empty_for_anchored_missing_result(self):
        with TemporaryDirectory() as tmp:
            llm=FixtureLLM('missing_single')
            with self.assertRaisesRegex(ValueError,'missing IDs'):
                self.run_local(tmp,llm)
            self.assertTrue(any(len(r)==1 for r in llm.requests))

    def test_id_diagnostics(self):
        with self.assertRaisesRegex(ValueError,r"missing=\['B'\].*duplicate=\['A'\].*foreign=\['C'\]"):
            check_ids({'resolutions':[{'id':'A'},{'id':'A'},{'id':'C'}]},
                      [{'id':'A'},{'id':'B'}],'id')

    def test_actual_llm_wrapper_retries_transport_but_releases_validation(self):
        class MockCompletions:
            def __init__(self): self.calls=0;self.validation_errors=0
            def create(self,**kwargs):
                self.calls+=1
                if self.calls==1:
                    raise TimeoutError('fixture transient timeout')
                payload=json.loads(kwargs['messages'][1]['content'])
                ids=payload['required_ids']
                # First usable multi-object response omits exactly one ID.
                if len(ids)>1 and self.validation_errors==0:
                    self.validation_errors+=1
                    ids=ids[:-1]
                data=dict(resolutions=[dict(id=oid,fields=[]) for oid in ids])
                message=SimpleNamespace(content=json.dumps(data),refusal=None)
                return SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop',message=message)],usage=None)
        client=MockCompletions()
        llm=object.__new__(LLM)
        llm._signature=['fixture','https://example.invalid/v1','fixture',16000]
        llm._api_key='not-a-real-key';llm.model='fixture';llm.base_url='https://example.invalid/v1'
        llm.retries=3;llm.max_tokens=16000;llm.calls=[];llm.json_mode=True
        llm.client=SimpleNamespace(chat=SimpleNamespace(completions=client))
        with TemporaryDirectory() as tmp, patch('specextra_common.time.sleep',return_value=None):
            result=self.run_local(tmp,llm)
            self.assertEqual(client.calls,3)
            self.assertEqual([r['status'] for r in llm.calls],['FAILED','FAILED','OK'])
            self.assertEqual(len(list(object_nodes(result))),5)

    @unittest.skipUnless(os.getenv('SPECEXTRA_TEST_RUN'),'optional real-run objects not supplied')
    def test_replay_real_failed_type_objects(self):
        root=Path(os.environ['SPECEXTRA_TEST_RUN'])/'_TYPE_ANALYSIS'
        found=set(); count=0
        for directory in ('IR','NMR','UVVIS','LIFETIMEDECAY'):
            for path in sorted((root/directory).rglob('spectrum_visual_information.json')):
                if not path.is_file():continue
                v=read_json(path); typ=v['spectrum_type']; found.add(typ); count+=1
                with TemporaryDirectory() as tmp:
                    llm=FixtureLLM('missing')
                    out=get_adapter(typ).resolve_local(Path(tmp),v,
                        read_text(path.parent/'caption.txt'),read_text(path.parent/'related_text.txt'),llm)
                    validate_preserved(v,out)
                    result=dict(object_nodes(out))
                    self.assertEqual(set(result),{oid for oid,_,_ in objects(v)})
                    sent={oid for call in llm.requests for oid in call}
                    for oid,kind,fields in objects(v):
                        if not image_evidence_quotes(fields) and kind!='panel':
                            self.assertNotIn(oid,sent)
                            self.assertEqual(result[oid]['spectroscopy_local']['fields'],[])
        self.assertEqual(found,{'IR','NMR','UV_VIS','LIFETIME_DECAY'})
        self.assertGreaterEqual(count,4)


if __name__=='__main__':
    unittest.main()
