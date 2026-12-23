"""Filesystem contract tests for stage viewer; no API/GPU/Qt required."""
import tempfile, unittest, json
from pathlib import Path
from result_visualizer import *

class ViewerTests(unittest.TestCase):
    def test_single_and_batch(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d); root=base/'paper_SpecExtra13'; root.mkdir()
            def put(p,data):
                p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(data),encoding='utf-8')
            def txt(p,data='x'):
                p.parent.mkdir(parents=True,exist_ok=True); p.write_text(data,encoding='utf-8')
            put(root/STATE,{'pdf':'paper.pdf','completed_step':5,'status':'PREPROCESSED'})
            f=root/'figure_0001'; txt(f/'figure.png'); txt(f/'sub_001.png'); txt(f/'caption.txt','Caption'); txt(f/'related_text.txt','Evidence')
            put(f/'results.json',{'single_composite_classification':{'result':'composite'},'subfigure_segmentation':{'files':['sub_001.png','../../unsafe.png']},'type':{'sub_001.png':'UV_VIS'}})
            self.assertEqual(discover_papers(base),[root]); self.assertEqual(discover_papers(root),[root])
            self.assertIsNone(stage_records(root,0)[0].page)
            put(root/'_GUI_FIGURE_INDEX.json',{'figures':{'figure_0001':{'figure_page':2,'figure_bbox_pdf':[1,2,3,4]}}})
            self.assertEqual(stage_records(root,0)[0].page,2)
            self.assertEqual(len(stage_records(root,1)[0].images),1)
            self.assertEqual(stage_records(root,2)[0].kind,'UV_VIS')
            self.assertEqual(len(stage_records(root,3)),1)
            row={'spectrum_id':'UV_VIS_001','spectrum_type':'UV_VIS','source_figure_folder':f.name,'source_image':'sub_001.png'}
            work=type_workspace(root,'UV_VIS'); self.assertEqual(work.name,'UVVIS')
            for scope in (root,work):
                folder=scope/'Spectra'/'UV_VIS'/'UV_VIS_001'; txt(folder/'spectrum.png'); txt(folder/'caption.txt'); txt(folder/'related_text.txt')
                put(scope/'Spectra'/MANIFEST,{'spectra':[row],'total':1,'counts':{'UV_VIS':1,'MS':0}})
            put(work/STATE,{'status':'COMPLETED','completed_step':9})
            put(folder/'local_formula_resolution.json',{'test':True}); put(folder/'restored_chemical_information.json',{'test':True}); txt(folder/'spectrum_card.html','<html>Test</html>')
            self.assertEqual(stage_records(root,3)[0].key,'UV_VIS_001')
            self.assertEqual(len(stage_records(root,4)),1); self.assertEqual(len(stage_records(root,5)),1)
            self.assertIn(('UV_VIS',9,'Completed'),status_rows(root,False,['UV_VIS','MS']))
            self.assertIn(('MS',6,'No target / Skipped'),status_rows(root,False,['UV_VIS','MS']))
            self.assertEqual(step_status({'status':'FAILED','failed_step':2,'completed_step':1},2),'Failed')
            self.assertEqual(step_status({'status':'RUNNING','completed_step':1},2,False),'Incomplete (previous run)')
            # Missing files / incomplete JSON never become invented data.
            (f/'results.json').write_text('{',encoding='utf-8'); self.assertEqual(stage_records(root,2),[])

if __name__=='__main__': unittest.main()
