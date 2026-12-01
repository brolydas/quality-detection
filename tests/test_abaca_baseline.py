"""Numeric feature and safe checkpoint round-trip checks for offline baseline."""
import tempfile
from pathlib import Path
import unittest
import importlib.util
import numpy as np
from PIL import Image
from fiber_quality.abaca_baseline import Baseline, features, FEATURE_VERSION


class BaselineChecks(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('fastapi'),'FastAPI unavailable in this local runtime')
    def test_web_baseline_checkpoint_integration(self):
        from io import BytesIO
        from fastapi.testclient import TestClient
        from fiber_quality.api import app
        client=TestClient(app)
        self.assertEqual(client.get('/abaca').status_code,200)
        image=BytesIO();Image.new('RGB',(64,64),'tan').save(image,format='PNG')
        response=client.post('/api/analyze',data={'task':'abaca-baseline'},files={'file':('sample.png',image.getvalue(),'image/png')})
        self.assertEqual(response.status_code,200,response.text)
        result=response.json()
        self.assertEqual(result['task'],'whole_image_grade_classification')
        self.assertIsNone(result['bounding_boxes'])
        self.assertIsNone(result['confidence_probability'])
        self.assertTrue(result['overlay_png'])

    def test_colour_changes_descriptor(self):
        a=features(Image.new('RGB',(320,180),'red'))
        b=features(Image.new('RGB',(320,180),'green'))
        self.assertEqual(a.shape,b.shape)
        self.assertTrue(np.isfinite(a).all())
        self.assertGreater(np.linalg.norm(a-b),1)

    def test_numeric_checkpoint_prediction(self):
        im=Image.new('RGB',(320,180),'red');x=features(im)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.npz'
            np.savez_compressed(path,mean=np.zeros_like(x),scale=np.ones_like(x),
                coef=np.zeros((8,len(x))),intercept=np.arange(8),classes=np.arange(8),
                names=np.array([str(i) for i in range(8)]),feature_version=FEATURE_VERSION)
            r=Baseline(path).predict(im)
            self.assertEqual(r['grade'],'7')
            self.assertEqual(r['decision_margin'],1)
            self.assertIsNone(r['confidence_probability'])
            self.assertIsNone(r['bounding_boxes'])
            self.assertFalse(r['banana_validated'])


if __name__=='__main__':unittest.main()
