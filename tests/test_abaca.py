"""Synthetic fixtures exercise data safeguards; they are not abaca model validation."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import yaml
from PIL import Image
from fiber_quality.abaca import GRADES, audit_dataset, load_dataset, AbacaDetector


class DatasetChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for s, split in enumerate(('train', 'valid', 'test')):
            for folder in ('images', 'labels'):
                (self.root / split / folder).mkdir(parents=True)
            for i in range(8):
                name = f'{split}_{i}'
                Image.new('RGB', (20,20), (i*25,s*80,60)).save(self.root/split/'images'/f'{name}.png')
                (self.root/split/'labels'/f'{name}.txt').write_text(f'{i} 0.5 0.5 0.8 0.8\n')
        self.data = self.root/'data.yaml'
        self.data.write_text(yaml.safe_dump(dict(names=list(GRADES), train='../train/images', val='../valid/images', test='../test/images')))

    def audit(self):
        return audit_dataset(self.data,self.root/'audit')

    def test_valid_export(self):
        normalized = self.audit()
        names,splits = load_dataset(normalized)
        self.assertEqual(len(names),8)
        self.assertEqual(splits['test'],self.root/'test'/'images')
        self.assertTrue(json.loads((self.root/'audit/audit.json').read_text())['audit_passed'])

    def test_duplicate_pixels_rejected(self):
        (self.root/'test/images/test_0.png').write_bytes((self.root/'train/images/train_0.png').read_bytes())
        with self.assertRaisesRegex(ValueError,'audit failed'):self.audit()

    def test_augmented_filename_family_rejected(self):
        (self.root/'train/images/train_0.png').rename(self.root/'train/images/shared.rf.aaa.png')
        (self.root/'train/labels/train_0.txt').rename(self.root/'train/labels/shared.rf.aaa.txt')
        (self.root/'test/images/test_0.png').rename(self.root/'test/images/shared.rf.bbb.png')
        (self.root/'test/labels/test_0.txt').rename(self.root/'test/labels/shared.rf.bbb.txt')
        with self.assertRaisesRegex(ValueError,'audit failed'):self.audit()

    def test_missing_label_rejected(self):
        (self.root/'test/labels/test_0.txt').unlink()
        with self.assertRaises(ValueError):self.audit()

    def test_invalid_boxes_rejected(self):
        for row in ['8 0.5 0.5 0.1 0.1','0 nan 0.5 0.1 0.1','0 0.5 0.5 -1 0.1','0 0.9 0.5 0.8 0.1','0 0.5 0.5 0.1']:
            with self.subTest(row=row):
                (self.root/'test/labels/test_0.txt').write_text(row)
                with self.assertRaises(ValueError):self.audit()

    def test_wrong_labels_rejected(self):
        cfg=yaml.safe_load(self.data.read_text());cfg['names'][0]='banana'
        self.data.write_text(yaml.safe_dump(cfg))
        with self.assertRaisesRegex(ValueError,'eight'):self.audit()

    def test_missing_class_rejected(self):
        (self.root/'test/labels/test_0.txt').write_text('')
        with self.assertRaises(ValueError):self.audit()

    def test_missing_weights_clear_error(self):
        with self.assertRaisesRegex(FileNotFoundError,'weights missing'):
            AbacaDetector(self.root/'absent.pt')

    def test_empty_detection_is_not_quality_grade(self):
        import numpy as np
        from types import SimpleNamespace
        detector=object.__new__(AbacaDetector)
        fake=SimpleNamespace(boxes=[],plot=lambda:np.zeros((20,20,3),dtype=np.uint8))
        detector.model=SimpleNamespace(predict=lambda *a,**k:[fake])
        result,overlay=detector.predict(Image.new('RGB',(20,20)))
        self.assertEqual(result['decision'],'no_detection')
        self.assertEqual(result['detections'],[])
        self.assertIsNone(result['physical_properties'])
        self.assertFalse(result['banana_validated'])
        self.assertEqual(overlay.size,(20,20))

    def test_invalid_confidence(self):
        detector=object.__new__(AbacaDetector)
        with self.assertRaises(ValueError):detector.predict(None,1.1)

    def test_train_selects_best_then_evaluates_test(self):
        from fiber_quality.abaca import train
        calls=[]
        fake=SimpleNamespace(train=lambda **kw:calls.append(kw),trainer=SimpleNamespace(best=self.root/'best.pt'))
        with patch.dict('sys.modules',{'ultralytics':SimpleNamespace(YOLO=lambda _:fake)}):
            with patch('fiber_quality.abaca.evaluate',return_value={'status':'mock'}) as evaluation:
                result=train(self.data,self.root/'run',epochs=2)
        self.assertEqual(result,{'status':'mock'})
        self.assertEqual(calls[0]['seed'],42)
        self.assertEqual(calls[0]['mosaic'],0)
        self.assertEqual(evaluation.call_args.args[1],self.root/'best.pt')

    def test_evaluation_records_test_metrics_and_hash(self):
        from fiber_quality.abaca import evaluate
        import numpy as np
        weights=self.root/'best.pt';weights.write_bytes(b'mock, not weights')
        metric=SimpleNamespace(box=SimpleNamespace(map50=0.8,map=0.6,mp=0.7,mr=0.75,
            maps=np.array([0.6]*8),ap_class_index=np.arange(8)),speed={'inference':10},save_dir=self.root/'eval')
        options=[]
        fake=SimpleNamespace(names=dict(enumerate(GRADES)),val=lambda **kw:options.append(kw) or metric)
        with patch.dict('sys.modules',{'ultralytics':SimpleNamespace(YOLO=lambda _:fake,__version__='mock')}):
            result=evaluate(self.data,weights,self.root/'eval')
        self.assertEqual(options[0]['split'],'test')
        self.assertEqual(result['map50'],0.8)
        self.assertEqual(len(result['weights_sha256']),64)
        self.assertTrue((self.root/'eval/metrics.json').is_file())


if __name__=='__main__':unittest.main()
