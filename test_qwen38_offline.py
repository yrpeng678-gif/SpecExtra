"""Offline tests for Step 3 cloud migration; no real API requests."""
import sys
import types
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

import SpecExtra_framework as fw
from test_offline import PNG
from specextra_common import VERSION, write_json, read_json

# The test environment may not contain the optional OpenAI SDK.
try:
    import openai
except ImportError:
    openai = types.ModuleType('openai')
    openai.OpenAI = Mock()
    sys.modules['openai'] = openai
import Step_3_Qwen_spectrum_type_classification as stage3

class TestQwen38(unittest.TestCase):
    def test_model_request(self):
        with tempfile.TemporaryDirectory() as td:
            image = Path(td) / 'figure.png'
            image.write_bytes(PNG)
            client = Mock()
            client.chat.completions.create.return_value = types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content='PXRD'))])
            label = stage3.classify_image_with_gpt(client, image, 'PXRD patterns')
            self.assertEqual(label, 'PXRD')
            args = client.chat.completions.create.call_args.kwargs
            self.assertEqual(args['model'], 'qwen3.8-flash')
            self.assertEqual(args['extra_body'], {'enable_thinking': False})
            self.assertEqual(args['messages'][0]['content'], stage3.SYSTEM_PROMPT)
            self.assertTrue(args['messages'][1]['content'][1]['image_url']['url'].startswith('data:image/png;base64,'))

    def test_framework_routes_step3_to_bailian(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdf = root / 'paper.pdf'
            pdf.write_bytes(b'test')
            write_json(root / fw.STATE_NAME, {'schema_version': VERSION, 'pdf_hash': 'test',
                       'completed_step': 2, 'steps': {}, 'status': 'RUNNING'})
            with patch.object(stage3, 'run_stage3', return_value={'Figure_1': {'figure.png': 'NON_SPECTRUM'}}) as run:
                state, ran = fw.preprocess(pdf, root, 'test', start_step=0, layout_model=None,
                    classifier_model='', segmentation_model='', dashscope_api_key='sk-test',
                    dashscope_base_url=fw.DASHSCOPE_BASE_URL, classification_model=fw.CLASSIFICATION_MODEL, device='0')
            self.assertTrue(ran)
            self.assertEqual(state['status'], 'NO_TARGET_SPECTRA')
            run.assert_called_once_with(root, api_key='sk-test', base_url=fw.DASHSCOPE_BASE_URL,
                                        model_name='qwen3.8-flash', overwrite=True)
            self.assertEqual(state['classification_signature'], [fw.DASHSCOPE_BASE_URL, 'qwen3.8-flash'])

    def test_credentials(self):
        for key, url in [('填写你的百炼API_KEY',fw.DASHSCOPE_BASE_URL),('sk-test','http://127.0.0.1:11434/v1')]:
            with self.assertRaises(Exception):
                fw.validate_dashscope(key,url,'qwen3.8-flash')
        fw.validate_dashscope('sk-test',fw.DASHSCOPE_BASE_URL,'qwen3.8-flash')

    def test_cached_classification_warning(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdf = root / 'paper.pdf'
            write_json(root / fw.STATE_NAME, {'schema_version': VERSION,'pdf_hash':'test','completed_step':5,
                'status':'PREPROCESSED','classification_signature':['http://127.0.0.1:11434/v1','qwen3-vl:4b-instruct']})
            fw.empty_manifest(root / fw.ROOT_NAME)
            with patch('builtins.print') as printer, patch.object(stage3,'run_stage3') as run:
                state, ran = fw.preprocess(pdf,root,'test',start_step=0,layout_model=None,classifier_model='',
                    segmentation_model='',dashscope_api_key='sk-test',dashscope_base_url=fw.DASHSCOPE_BASE_URL,
                    classification_model=fw.CLASSIFICATION_MODEL,device='0')
                self.assertFalse(ran)
                run.assert_not_called()
                self.assertTrue(any('[WARNING]' in str(c) for c in printer.call_args_list))

if __name__ == '__main__':
    unittest.main()
